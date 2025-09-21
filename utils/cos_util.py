import os
import logging
import yaml
import mimetypes
from dataclasses import dataclass
from typing import Optional

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


# 日志系统
def _build_logger() -> logging.Logger:
    logger = logging.getLogger("unicom_cos")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        fmt = logging.Formatter("[%(levelname)s] %(message)s")
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


logger = _build_logger()


# 读取cos配置文件
@dataclass
class COSConfig:
    access_key: str
    secret_key: str
    service_endpoint: str
    region: str
    account: str
    use_https: bool = False
    bucket: str = "ai-nanjing"
    key_prefix: str = "ai-competition/"

    @property
    def endpoint_url(self) -> str:
        scheme = "https" if self.use_https else "http"
        # S3兼容服务常用自定义 endpoint
        return f"{scheme}://{self.service_endpoint}"


def load_config(yaml_path: str = "../config/cos.yaml") -> COSConfig:
    """
    从 YAML 载入配置
    """
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"未找到配置文件：{yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    cos = data.get("cos", {})
    # 字段名对齐（驼峰转下划线在这里直接手动映射）
    return COSConfig(
        access_key=cos.get("accessKey", "").strip(),
        secret_key=cos.get("secretKey", "").strip(),
        service_endpoint=cos.get("serviceEndpoint", "").strip(),
        region=cos.get("region", "").strip(),
        account=str(cos.get("account", "")).strip(),
        use_https=bool(cos.get("useHttps", False)),
        bucket=cos.get("bucket", "ai-nanjing").strip(),
        key_prefix=cos.get("keyPrefix", "ai-competition/").strip(),
    )


# 联通云cos主体功能, 只有上传
class UnicomCOS:

    def __init__(self, cfg: COSConfig):
        self.cfg = cfg

        session = boto3.session.Session()
        self.s3 = session.client(
            service_name="s3",
            region_name=cfg.region,
            endpoint_url=cfg.endpoint_url,
            aws_access_key_id=cfg.access_key,
            aws_secret_access_key=cfg.secret_key,
            config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
        )

        logger.info("COS 客户端已初始化（区域：%s，endpoint：%s）", cfg.region, cfg.endpoint_url)

    def _guess_mime(self, filename: str) -> str:
        ctype, _ = mimetypes.guess_type(filename)
        return ctype or "application/octet-stream"

    def _build_object_key(self, object_name: Optional[str], local_path: str) -> str:
        """
        构造对象 Key：固定前缀 + 文件名（支持自定义 object_name）
        """
        if object_name:
            name = object_name.strip().lstrip("/")
        else:
            name = os.path.basename(local_path)
        key = f"{self.cfg.key_prefix}{name}"
        # 统一把多余的斜杠清理掉
        key = key.replace("//", "/")
        return key

    def _build_public_url(self, key: str) -> str:
        return f"{self.cfg.endpoint_url}/{self.cfg.bucket}/{key}"

    def upload_file(self, local_path: str, object_name: Optional[str] = None) -> str:
        """
        上传文件（仅上传）
        :param local_path: 本地文件路径
        :param object_name: 远端文件名（可选，默认使用本地文件名）；最终会加上固定前缀 `ai-competition/`
        :return: 成功时返回对象地址（基于 endpoint 的 path-style URL）
        :raises: RuntimeError 统一抛出异常信息（中文）
        """
        if not os.path.isfile(local_path):
            raise RuntimeError(f"本地文件不存在：{local_path}")

        key = self._build_object_key(object_name, local_path)
        content_type = self._guess_mime(local_path)

        logger.info("开始上传：%s -> s3://%s/%s", local_path, self.cfg.bucket, key)

        try:
            # 仅上传，不做 ACL/权限变更
            self.s3.upload_file(
                Filename=local_path,
                Bucket=self.cfg.bucket,
                Key=key,
                ExtraArgs={"ContentType": content_type},
            )
            url = self._build_public_url(key)
            logger.info("上传成功：%s", url)
            return url

        except (ClientError, BotoCoreError) as e:
            # 捕获底层异常，向上抛出中文错误
            logger.error("上传失败：%s", str(e))
            raise RuntimeError(f"上传失败：{e}") from e
        except Exception as e:
            logger.error("发生未知错误：%s", str(e))
            raise RuntimeError(f"发生未知错误：{e}") from e
