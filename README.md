# V2：可投稿版本

**题目**　How much of RO/NF rejection is chemistry and how much is operation? A study-grouped
re-analysis of 1,075 Open Membrane Database records

**状态**　正文 + 图 + 表 + 补充材料已完成，数据与代码可从头复现；尚未投稿。

## 交付物

| 文件 | 说明 |
| --- | --- |
| `manuscript\Manuscript_V2.docx` | 英文正文，14 页，5 表 6 图，Elsevier 格式（Times New Roman 11 pt，A4） |
| `manuscript\Manuscript_V2_CN.docx` | 中文全文，16 页，同一套数据与结论，供组内汇报/中文期刊使用 |
| `manuscript\Cover_Letter.docx` | 投稿信（Desalination），一页半，含三项结论与七条报告规范 |
| `manuscript\manuscript.md` / `manuscript_zh.md` | 中英文正文源文件。改文字改这里，再跑 `07_build_docx.py` / `09_build_docx_zh.py` 重新生成 docx |
| `manuscript\Supporting_Information_V2.docx` | 补充材料：特征分组、合并类别、最大 20 篇文献、全部交叉验证数值、复现步骤 |
| `figures\fig1..fig6*.png` | 300 dpi 图件，可直接提交 |
| `tables\tables.docx` | 五张表的独立版本（正文中已内嵌） |
| `data\omd_v2.csv` | 建模表：1,075 条 × 29 特征，含诊断用的 A/B/Rreal |
| `data\dataset_meta.json` | 分组定义、清洗流程日志、合并类别清单 |
| `results\*.json` / `*.csv` | 每一个出现在正文里的数字的来源 |
| `src\01..10_*.py` | 全流程脚本，按编号顺序运行 |

## 复现

```
python src/01_build_dataset.py      # 原始导出 -> omd_v2.csv（会打印完整筛选日志）
python src/02_train_evaluate.py     # 交叉验证，3 种子，嵌套网格搜索
python src/02c_probe_targets.py     # 三个目标 × 两种划分 × 三种特征集
python src/02d_identity_check.py    # CP 恒等式诊断
python src/03_explain.py            # 精确 TreeSHAP + 文献级 bootstrap + 消融
python src/04_figures.py            # 六张图
python src/05_tables.py             # 五张表
python src/06_check_refs.py         # 用 Crossref 逐条核对参考文献
python src/07_build_docx.py         # md -> 投稿用 docx
python src/08_build_si.py           # 补充材料
```

依赖：Python 3.12，xgboost 3.4、scikit-learn 1.10、shap 0.54、pandas 3.0、numpy 2.3、
scipy 1.18、matplotlib 3.11。

## 核心结论

1. **语料是文献的集合，不是膜的样本。** 截留率、水渗透率、盐渗透率的方差分别有 60%、69%、
   68% 位于文献之间；文献内标准差 2.95 个百分点，整体 12.32。
2. **随机划分测的是文献身份。** 随机 5 折 R² = 0.46，按文献分组 5 折 R² = 0.02。
   误差全部集中在低截留率端：Robs < 50% 的 20 条平均绝对误差 59 个百分点。
3. **CP 是水通量的代数重编码。** 89% 的记录 CP = exp(Jw/kf)，kf 固定取 100；反解出的 kf 中位数
   104（IQR 101–121）；同一恒等式用 CP、压力、盐度重建水渗透率，r = 0.92、中位误差 2.2%。
4. **去掉 CP 之后没有任何目标可跨文献预测**（R² 分别 −0.09 / −0.07 / −0.08）。
5. **"操作 vs 化学"的拆分不可识别。** 48% 对 50%，但 95% 区间跨约 10 个百分点，两侧不独立
   （CP 由通量构成，通量由 A 和压力构成），且删掉最大的一篇文献（48 条）后化学份额从 34% 掉到 9%。

## V1 → V2 修改对照

| # | V1 的问题 | V2 的处理 | 证据 |
| --- | --- | --- | --- |
| 1 | 540 条 = 对因变量截断（Robs < 98%），删掉全部商用 RO 膜，正文未披露 | 从原始导出重建 1,075 条 / 187 篇，**不截断因变量**；把 6 条分数形式的 Robs 换算成百分数；重复行去重 | `data/dataset_meta.json` → `flow` |
| 2 | 至少 8 条参考文献不存在或信息错误 | 20 条全部经 Crossref 核对，含 DOI、卷、页；脚本可重跑 | `results/ref_candidates.json` |
| 3 | 正文结论与自家图矛盾（如"40 bar 后贡献转负"，图上为 +4） | 所有结论由脚本直接产出；依赖图旁配边际直方图，说明"台阶"来自离散设计点 | `results/explain.json`、Fig. 5 |
| 4 | 方法写"分层 5 折 + 网格搜索 + 3 个种子"，代码里都没有；"CoV < 4%" 实为 6.8% | 按文献分组 5 折 × 3 种子 × 嵌套网格搜索，正文与代码逐项对应；不确定度改为文献级 bootstrap 1000 次 | `src/02_*.py`、Table 2 |
| 5 | CP 被当作独立解释变量，实际是 exp(Jw/100) | 单独诊断（Table 5、Fig. 3），并做 drop-CP 消融 | `results/identity_check.json` |
| 6 | 随机 KFold 忽略 111 篇文献的组效应，R² 0.48 为泄漏 | 主结果为 GroupKFold by reference：0.46 → 0.02；并证明"截断 + 随机"能复现 0.49 | Table 2、Table 3 |
| 7 | PVA 的 48 条全部来自单一 1993 年研究，被当作化学结论 | 用留一文献法把它作为反例：删掉它，化学份额 34% → 9% | Fig. 6 |
| 8 | 48.9 / 51.1 的拆分无不确定度，且把 structure/modification 计入 chemistry | 六个组分开报，全部带 95% 区间；structure 与 modification 单列 | Table 4 |
| 9 | 数据文件 id 907 行列错位、出现 B = −0.416 | 按列名映射重建，A/B 只作诊断、不入模型 | `src/01_build_dataset.py` |
| 10 | fig4 与 fig2c 是同一张图；PDP 无 colorbar、刻度重叠；fig2 仅 575 px | 六张图重新绘制，300 dpi，无重复面板 | `figures\` |
| 11 | 未引 OMD 原始文献 | 已引 Ritt et al. 2022, J. Membr. Sci. 641, 119927 | 参考文献 [6] |

## 投稿前还需要你确认

1. 作者信息：`manuscript.md` 里邮箱仍是占位符 `(add address)`，请填。
2. 目标期刊：建议 *Journal of Membrane Science*（方法学/数据库批评类可投）、
   *Desalination*、或 *Environmental Science & Technology*（若强调"数据驱动结论的可复现性"）。
   现稿按 Elsevier 格式排版，改投 ACS 需调参考文献样式。
3. 数据与代码仓库：`https://github.com/QZB-QQ/OMD-XGBoost-SHAP` 目前还是 V1 的内容，
   需要把 `V2_可投稿\src`、`data`、`results` 推上去；Zenodo DOI 需重新发布新版本。
4. 可选：图形摘要（graphical abstract）尚未做，很多 Elsevier 期刊现在要求或鼓励。

## 存档

- Zenodo 当前版本 **v2.0.1**：https://doi.org/10.5281/zenodo.25178990
- 概念 DOI（永远指向最新版，正文中引用的是这个）：https://doi.org/10.5281/zenodo.23618722
- GitHub：https://github.com/QZB-QQ/OMD-XGBoost-SHAP （main 分支 = v2.0.1 内容，旧版仍在 v1.0.0 标签里）
