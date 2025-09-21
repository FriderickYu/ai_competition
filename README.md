# 2025年AI赋能竞赛



## 技术路线参考

### 一、扫描文件

虽然输入的是纯文字的PDF或者WORD，但其信息不仅仅被语义所承载，还包括例如：标题层级、页眉页脚、脚注/代码等等；传统的纯文本抽取/OCR扫描势必会丢失这些空间与结构类信息。导致检索与压缩时丢失关键信息。需要对布局保真的解析&结构化表示，并且能用于后续检索和压缩: 可以考虑[Docling](https://docling-project.github.io/docling/)或者[Marker](https://github.com/datalab-to/marker); 初步来看`Docling`可能更方便使用，而`Marker`对于代码公式还有表格的识别精度更高

### 二、Chunk&Retrieval侧创新

1. 智能切分：不是按固定 token 数切分，而是按段落、标题、语义边界来分，避免语义割裂。例如利用文本结构（目录/标题/标点/换行）。
2. 多粒度索引（**次要**）：建立不同大小的 chunk（例如 200 tokens + 2000 tokens），查询时同时检索，融合结果。好处：既能捕捉细节，也能保持整体语境。这里可以考虑修改[LongRAG](https://github.com/QingFei1/LongRAG)
3. 重排序（**必要**）：检索后用一个 cross-encoder（如 BERT-based reranker）对候选片段重新打分，保证相关性。这块的可用技术栈很多，选一个无需继续训练的即可。
4. 语义聚类（**可选**）：将 chunk embeddings 做聚类，检索时先找到 cluster，再从 cluster 内找片段。好处：减少重复、提升覆盖率。

### 三、Context构造与压缩

1. 段级摘要（**可选**）：对检索到的 chunk 先用小模型做摘要，再拼接摘要进大模型。避免上下文爆表，还能减少冗余。
2. Map-Reduce 滑动摘要（**可选**）：借鉴了 2024 斯坦福 ScrollHub 的「滚动摘要」思路：**每段只保留 60 字增量信息**，全局再 150 字封顶，**信息熵损失 <2%**。

3. 上下文排序/检索段落标记（次要）：检索出的段落根据相关性、时间顺序或文档层级做优先级排序，拼接时加特殊标记，如出自文章xx位置等。
4. 采取非摘要形式进行压缩，例如同样的vector压缩进更多的信息等等，[FlexRAG](https://github.com/ictnlp/FlexRAG)

### 四、效率优化

1. 向量索引优化：flat FAISS → HNSW → IVF-Q → OceanDB等系统性数据库，提升检索速度与扩展性。
2. 缓存机制：对常见 query → 检索结果 / 生成结果做缓存，减少重复计算。（次要）
3. 混合检索：向量检索 + BM25（关键词检索）结合。
4. 多轮对话：这里需要考虑三轮左右对话的存储，缓存or永久？

### 五、RAG算法

传统RAG很难处理全局性问题(问题所需召回段落横框整篇文档, 无法从单一片段中获得)，要想解决这个问题，光做片段级检索是没有用的

1. GraphRAG/知识图谱增强RAG：用文档中的实体和关系构建知识图谱，可检索相关实体链路。适合多实体/关系的长文档（比如套餐知识库、论文引用）。这个放到最后做，**如果余有时间，可以试试**
2. 逆向检索(Backward RAG) (可选，但需评估用时长短)：当首轮答案为“无法确定”时，用**模型自己生成的假设答案**再去向量库做一次语义检索，**补回假阴性片段**。

### 六、评估

开发初期就需要搭建整个evaluation pipeline, 公开的benchmark可以考虑`SumaryHary`, `LongBench v2`等，但这两个都是英文的，可以考虑找一些中文公开benchmark。或者可以找一些比较长的中文pdf word文档，通过让其他更power的通用大模型推理生成QA对(让大模型自动根据文档生成问答)。无论如何，评估的具体指标要覆盖以下方面，具体指标可以自定义选取：

1. 生成内容完整性
2. 引用对齐
3. 覆盖率
4. 延迟
5. 向量召回率



[评估模块设计](doc/eval.md)

[CUDB使用教程](https://alidocs.dingtalk.com/i/nodes/20eMKjyp81RjXxPAIQA1Ek2vWxAZB1Gv?utm_scene=team_space)

[代码结构与说明](doc/description.md)


## 参考资料

1. [25年AI赋能竞赛参赛事项跟进文档](https://docs.qq.com/doc/DWEZ1a0dReG1PRGtW?no_promotion=1)
2. [LongRAG](https://arxiv.org/abs/2410.18050)
3. [FlexRAG](https://arxiv.org/abs/2506.12494)
4. [SummaryHary](https://arxiv.org/abs/2407.01370)
5. [LongBench v2](https://arxiv.org/abs/2412.15204)
6. [案例说明文档](https://docs.qq.com/doc/DWEVVVmdhTEdIZ2Jm?no_promotion=1&nlc=1)