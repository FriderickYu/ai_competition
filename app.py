import os
import logging
import tempfile
import uuid

from flask import Flask, request, jsonify

from utils.cos_util import load_config, UnicomCOS

logger = logging.getLogger("upload_api")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(ch)

# 初始化 Flask
app = Flask(__name__)

# 初始化 COS 客户端
cfg = load_config("config/cos.yaml")
cos = UnicomCOS(cfg)


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify({"ok": True, "status": "healthy"})


@app.route("/upload", methods=["POST"])
def upload():
    trace_id = str(uuid.uuid4())

    if "file" not in request.files:
        return jsonify({
            "ok": False,
            "status_code": 400,
            "trace_id": trace_id,
            "error": "缺少文件字段 file"
        }), 400

    file = request.files["file"]
    object_name = request.form.get("object_name") or file.filename

    # 保存到临时文件
    suffix = os.path.splitext(file.filename or "")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
        temp_path = tf.name
        total = 0
        while True:
            # 1MB 分块
            chunk = file.stream.read(1024 * 1024)
            if not chunk:
                break
            tf.write(chunk)
            total += len(chunk)
            logger.info("[trace_id=%s] 正在写入临时文件: %d 字节", trace_id, total)

    try:
        logger.info("[trace_id=%s] 开始上传到 COS: %s (object_name=%s)", trace_id, temp_path, object_name)
        url = cos.upload_file(temp_path, object_name=object_name)
        logger.info("[trace_id=%s] 上传完成，总大小: %.2f MB", trace_id, total / (1024 * 1024))

        return jsonify({
            "ok": True,
            "status_code": 200,
            "trace_id": trace_id,
            "file_name": file.filename,
            "object_name": object_name,
            "bucket": cos.cfg.bucket,
            "region": cos.cfg.region,
            "size_bytes": total,
            "url": url
        })
    except Exception as e:
        logger.error("[trace_id=%s] 上传失败: %s", trace_id, str(e))
        return jsonify({
            "ok": False,
            "status_code": 500,
            "trace_id": trace_id,
            "file_name": file.filename if file else None,
            "object_name": object_name,
            "bucket": cos.cfg.bucket,
            "region": cos.cfg.region,
            "error": str(e)
        }), 500
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
