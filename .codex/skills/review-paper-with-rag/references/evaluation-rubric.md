# 论文对比与推荐评分规则

## 目录

- [证据等级](#证据等级)
- [效果比较](#效果比较)
- [五维评分](#五维评分)
- [用户可读报告](#用户可读报告)
- [机器可读契约](#机器可读契约)

## 证据等级

| 等级 | 可接受来源 | 允许用途 |
|---|---|---|
| A | 目标或相关论文全文中的表、图、实验段落，可定位页码和章节/表图号 | 核心创新、实验值、效果计算和正常评分 |
| B | 作者/arXiv/出版社官方摘要或元数据 | 验证论文主题和摘要明确写出的结论；缺少上下文时不做精细比较 |
| C | 学术搜索摘要、检索片段或可信二手来源 | 仅发现候选和说明待核验信息 |
| D | 模型推断、记忆或无来源内容 | 不得写成事实，不得进入数值和评分 |

所有创新、效果和局限性结论都要绑定 evidence ID。只有 A 级证据，或明确列出结果的 B 级
官方摘要，才能填写“已核验”数值。C/D 级数值设为 `null`。

## 效果比较

仅在任务、数据集、数据划分、指标定义与方向、模型规模和训练设置基本一致时设置
`comparable=true`。否则列出原始报告值但不计算差值，并说明不可比原因。

- `absolute_delta = paper_value - baseline` 表示原始变化。
- 越低越好的指标用 `baseline - paper_value` 表示改善量。
- 百分比指标的绝对改善单位为百分点（pp），不是百分比。
- `relative_delta_pct = 改善量 / abs(baseline) * 100`；基线为 0 时设为 `null`。
- 来源冲突时并列展示，不自行选择更有利的值。
- 将结果来源标记为 `reported`、`reproduced` 或 `measured`。

比较条件确认后运行：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' `
  'E:\rag\.codex\skills\review-paper-with-rag\scripts\calculate_effect.py' `
  --baseline 75.2 --paper-value 77.1 --direction higher --unit percentage --comparable
```

## 五维评分

每项只给 0–5 整数，再按权重换算为 100 分。

| 维度 | 权重 | 0 分 | 3 分 | 5 分 |
|---|---:|---|---|---|
| 创新性 | 25 | 无可辨识差异 | 相对直接近邻有明确增量 | 新机制明确，且被多篇近邻对照证据支持 |
| 实证效果 | 25 | 无已核验结果 | 至少一个同条件强基线并有消融 | 多基准、强基线、消融与稳健性证据齐全 |
| 方法严谨性 | 20 | 比较不可用 | 标准划分且比较基本公平 | 控制变量、统计检验或误差分析完备 |
| 可复现性 | 15 | 关键信息缺失 | 代码或配置部分公开 | 代码、数据、配置齐全且可运行 |
| 相关性与价值 | 15 | 与用户目标不匹配 | 直接相关 | 高度匹配且有明确落地路径 |

星级映射：90–100 为 5 星，75–89.9 为 4 星，60–74.9 为 3 星，40–59.9 为 2 星，
0–39.9 为 1 星。

证据封顶规则：

- 目标论文解析失败且核心信息不可获取：暂不评级。
- 主结果无法核验：实证效果最高 1 分，最终最高 3 星。
- 核心创新、主结果、关键基线任一缺少 A 级证据：最终最高 4 星。
- 所有核心证据齐全时才允许 5 星。

LLM 依据证据给出五维整数分和理由，然后运行 `scripts/score_review.py` 完成加权及封顶。

## 用户可读报告

按以下顺序呈现：一句话结论、目标论文方法、相关论文对照表、可比效果表、评分卡、未知项与
检索边界。每项效果必须包含数据集、划分、指标、方向、基线值、论文值、差值、结果来源、
是否可比和证据 ID。

## 机器可读契约

```json
{
  "target_paper": {
    "title": "",
    "authors": [],
    "year": null,
    "venue": null,
    "doi_or_arxiv": null,
    "parse_status": "complete|partial|failed"
  },
  "paper_summary": {
    "problem": "",
    "method": "",
    "contributions": [{"claim": "", "evidence_ids": []}]
  },
  "related_papers": [
    {
      "title": "",
      "year": null,
      "doi_or_arxiv": null,
      "relation": "prior|concurrent|follow_up|baseline",
      "relevance_reason": "",
      "method_difference": "",
      "effects": [
        {
          "dataset": "",
          "split": null,
          "metric": "",
          "direction": "higher|lower",
          "baseline": null,
          "paper_value": null,
          "absolute_delta": null,
          "relative_delta_pct": null,
          "comparable": false,
          "result_origin": "reported|reproduced|measured",
          "verification": "verified|author_claim_unverified|not_reported",
          "evidence_ids": []
        }
      ]
    }
  ],
  "evidence": [
    {
      "id": "E1",
      "paper": "",
      "source_type": "fulltext|official_abstract|metadata|search_snippet|secondary",
      "locator": {"page": null, "section": null, "table_or_figure": null},
      "url_or_identifier": "",
      "support": "",
      "grade": "A|B|C|D"
    }
  ],
  "scorecard": {
    "novelty": {"score_0_5": 0, "reason": "", "evidence_ids": []},
    "empirical_effect": {"score_0_5": 0, "reason": "", "evidence_ids": []},
    "methodological_rigor": {"score_0_5": 0, "reason": "", "evidence_ids": []},
    "reproducibility": {"score_0_5": 0, "reason": "", "evidence_ids": []},
    "relevance_and_value": {"score_0_5": 0, "reason": "", "evidence_ids": []},
    "raw_score_0_100": 0,
    "evidence_coverage": {"innovation": false, "main_result": false, "key_baseline": false},
    "cap_applied": false,
    "cap_reason": null,
    "final_stars": null,
    "recommendation": "recommend|conditional|not_recommend|insufficient_evidence"
  },
  "unknowns_and_limits": [],
  "search_trace": {"queries": [], "sources": [], "searched_at": ""}
}
```
