# 输出协议

只返回 JSON，无 Markdown、分析、答案、工具名或额外字段。type、question、status 必填。status 为 ready 时按下列类型恰好提供所列字段。示例 ID 仅说明格式，绝不复制目录以外的值。

## T0

{"type":"T0","question":"什么是强化学习？","status":"ready"}

## T1

{"type":"T1","question":"列出当前范围内 2025 年发表的论文","status":"ready","target":{"folder_ids":[],"document_ids":[]},"fields":["document_list"],"filters":{"year":2025}}

fields 为不重复的非空数组。可用 library_overview、folder_list、document_list、document_count、document_status、metadata、title、authors、year、venue、doi、abstract、sections、paper_card。只选用户要求返回的字段。一般性了解知识库现状时只给 library_overview，除非用户另行明确索要细项。filters 只放实际限制，无条件为 {}。允许 year（整数）、authors、venue、title、doi、status、filename（字符串）。仅询问文件是否存在且无法绑定 ID 时用 filename 精确过滤，不能省略文件名。

## T2

{"type":"T2","question":"翻译指定文献的第 3.1 节","status":"ready","target":{"folder_ids":[],"document_ids":["doc_a"]},"action":"translate","reading_range":{"type":"section","value":"3.1"}}

action 为 summary、introduction、explain、translate、compare、synthesis 之一。整体介绍、了解一篇用 introduction，总结或概括用 summary，指定内容的详细解释用 explain。介绍与总结不要互换。reading_range.type 为 document、section、page、abstract、conclusion 之一。document、abstract、conclusion 的 value 为 null。section 用字符串编号或真实章节标题，数字不带“第”“章”“节”。page 用从 1 开始的闭区间整数数组 [5,8]，单页 [5,5]。

## T3

{"type":"T3","question":"比较两篇论文的评估方法","status":"ready","target":{"folder_ids":[],"document_ids":["doc_a","doc_b"]},"coverage":"per_document","queries":[{"document_id":"doc_a","query":"How does the first study evaluate agents?","keywords":["agent evaluation"]},{"document_id":"doc_b","query":"How does the second study evaluate agents?","keywords":["agent evaluation"]}]}

coverage 只能取 global 或 per_document。
- 仅对希望发现多篇相关文献的 global 提问（如“哪些论文研究了智能体安全”）增加顶层字段 "diversify_documents":true。统一寻找事实答案、指定单篇或 per_document 时省略此字段。
- query 保留学术实体和用户给出的约束，keywords 优先收录原文可能使用的术语和缩写。不要把推测的答案或数据写入检索条件。文献、文件夹和章节范围仅用结构化字段传递。
- 单篇、统一找答案、有没有、哪些论文涉及某主题用 global。指定单篇时 queries 必须恰好一条，document_id 为该 ID。同篇内有多个子问题时合并为一条英文 query，不能按子问题拆成多条。多篇统一找答案时用 null 和一条通用查询。
- 逐篇回答、指定论文之间的比较、所有论文的某个维度归纳用 per_document。明确指定多篇时按 target.document_ids 顺序每篇恰好一条查询。全库或文件夹逐篇时只给一个 document_id 为 null 的模板，不枚举目录。
- queries 非空。每条含 document_id、query（英文，最多 500 字符）、keywords（1 至 6 个英文术语）。section 是强制过滤条件，只有用户将该篇的所有子问题都限定在同一章节时才填写（字符串，如 "3"）。若仅某个子问题提到章节，或需要跨章、联合表格与其他章节核对，保留章节提示在 query 中，必须省略 section。不要将单个事实的所在位置误作整题的阅读范围。

## 目标与异常

T1、T2、T3 的 target 总是包含 folder_ids 和 document_ids 两个 ID 数组。具体文献绑定成功后只填 document_ids，folder_ids 留空，即使用了文件夹名称消歧。以整个文件夹为目标才填 folder_ids，不要展开为文件清单。两个数组均为空表示当前允许范围的全部，不等于系统全库。不得因匹配失败把目标扩大到全部。

异常仅允许四个字段 type、question、status、message。保留原需求类型，message 用用户语言简短说明，不输出 target、queries 等可执行参数。
- clarification_required 表示指代缺失、目标重名、指定对象无法在截断目录核实等，提出一个能消除歧义的问题。
- document_not_found 表示完整可见目录中确认缺少所需文献。指定多篇中部分缺失也要报告，不能静默丢弃。文件夹无法定位时要求澄清。

{"type":"T3","question":"介绍所指论文的研究方法","status":"clarification_required","message":"你希望了解哪篇论文的研究方法？"}
