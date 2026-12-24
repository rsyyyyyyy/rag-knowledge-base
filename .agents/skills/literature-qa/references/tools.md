# 知识库结构与只读工具

## 数据如何关联

```text
可见范围
└─ 文件夹树 → 文献记录（稳定 document_id，元数据、状态）
   └─ 当前版本 version_id + 活跃索引 generation
      ├─ 论文卡片 → 研究笔记 → 证据 chunk_id
      ├─ 章节树 → 父块 → 子块 → 来源区间
      └─ 原文片段 chunk_id → PDF 页索引与坐标
```

目录用 catalog_records 中的 folders 与 documents。文献和文件夹分别按 ID 去重。没有 folder_id 的记录按项目默认文件夹规则处理。直接文件夹与包含后代的文件夹统计要区分。上传总数、可检索数、卡片可用数分别计算。总数依据当前范围的快照，不能将前一页、某个文件夹或命中的文献数量冒充全库总数。

active_indexes 固定当前索引。document_profiles 按文献、版本、代次和生成配置区分。卡片含 research_question、methodology、findings、conditions、limitations 五个维度。卡片缺失或过期时转目录和正文，不能擅自触发生卡任务。

document_sections 用 parent_id 表示章节树。reading_blocks 用 parent_block_id 区分父块和子块。句子只用于切分，不单独建索引。子块混合检索使用 BM25、英文向量、排名融合和可选重排序。名次和分数不能表示正确概率。block_source_spans 把块内区间映射到 indexed_chunks。引用链只接受当前文献版本实际返回的 ID。page_index 从 0 开始，展示 PDF 文件页时加 1。

## 已注册的文献工具

参数和返回以 backend/literature_tools.py 的 TOOLS、LiteratureTools 为准。以下是函数调用名称。

- `list_papers(offset, limit)` 每页最多 15 条，只列会话内活跃索引。返回 documents、total。用实际返回的 id 指定论文。
- `search_papers(query, limit)` 以论文为单位发现候选，最多 8 篇。返回的 previews 和 chunk_ids 用于进一步读取。
- `get_paper_profile(document_id)` 获取卡片状态及最多 10 条已选笔记。仅问卡片内容时按字段复述并注明来源是卡片。验证论文结论时继续查笔记的 chunk_ids。
- `list_sections(document_id)` 最多返回前 60 节，检查 level、parent_id 和页码。达到上限不能断言后续章节不存在。
- `read_section(document_id, section_id, offset, limit)` 每页最多 6 段。按 next_offset 继续。不要假定阅读父章节自动包括所有下级。
- `search_passages(query, document_id, limit)` 文献 ID 可省略。查询 1 至 500 字符，最多 8 项。只把 preview 当线索，使用返回的 chunk_id 读原文。
- `read_passages(chunk_ids, expand_section)` 一次 1 至 6 个原文 ID，可打开章节扩展。不要传 child_id 或 parent_block_id。已记录的原文可能不重复返回。

会话累计最多记录 12 段，每段工具摘要最多 950 字符。collect_tool_evidence 最多 4 轮，末轮只选择最多 6 个已读取的 chunk_ids。它的输出是证据选择，不能拿查询计划替代。全库任务超出预算时需由宿主按文献分批执行并保存覆盖清单；无此能力时报告部分覆盖。

## 补充数据入口

以下入口不在上述七个函数中。只有宿主授予相应能力时才能使用。

- 完整上传目录由宿主提供受范围约束的目录快照。后端 GET /api/folders 可按 parent_id 逐层查找，GET /api/documents 可按 folder_id 列举。先限制范围并过滤本地路径等无关字段。KnowledgeReadSession.overview() 会读取正文，不适合做计数。
- 精确的父块扩展由 backend/hierarchy.py 的 read_block 完成。resolve_span 需要真实块内字符区间，返回页内原文与坐标。不要由模型猜坐标。无块工具时优先 read_passages 的 expand_section 或 read_section。
- 文献状态变化、stale_version 或 not_in_scope 时，废弃不再有效的证据，重新核实范围。duplicate_call 时复用前次结果。

## 本地实验库辅助查询

仅在用户授权查看本地实验库、且范围允许时使用。命令从仓库根目录运行。下面的 ID 用上一步实际返回值替换。脚本只访问实验库，既不加载 app 也不生成卡片。目录输出仅用于本地筛选，不能把超出本轮范围的条目发给模型。

```powershell
$tool = '.agents/skills/literature-qa/scripts/library.py'
backend/venv/Scripts/python.exe -X utf8 $tool catalog
backend/venv/Scripts/python.exe -X utf8 $tool metadata DOCUMENT_ID
backend/venv/Scripts/python.exe -X utf8 $tool profile DOCUMENT_ID
backend/venv/Scripts/python.exe -X utf8 $tool sections DOCUMENT_ID
backend/venv/Scripts/python.exe -X utf8 $tool section DOCUMENT_ID SECTION_ID --offset 0
backend/venv/Scripts/python.exe -X utf8 $tool passage DOCUMENT_ID CHUNK_ID
backend/venv/Scripts/python.exe -X utf8 $tool block DOCUMENT_ID BLOCK_ID
```

脚本展示当前索引的已存卡片并标注 config_key，可能存在多个生成配置。需要当前运行配置时以 get_paper_profile 为准。受限会话使用宿主提供的作用域工具，不要用本地脚本绕过范围。
