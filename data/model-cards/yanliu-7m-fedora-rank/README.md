# 砚流 7M Fedora Rank

[models-v5](https://github.com/NEX-S/yanliu/releases/tag/models-v5) 提供可选的离线 CPU 排序模型。默认下载仍为 models-v2 的 4M。7M 模型有 7,188,992 个参数，6 层、256 隐藏维、4 个注意力头，字符表大小 9,506，位置窗口 64。运行时只加载一份 INT8 权重，不需要教师模型或网络。

## 校验和安装

将发布页的 `yanliu-7m-fedora-rank.tar.gz` 和 `SHA256SUMS` 下载到同一个空目录，在该目录执行：

```sh
sha256sum -c SHA256SUMS && tar -xzf yanliu-7m-fedora-rank.tar.gz
```

先按[项目说明](https://github.com/NEX-S/yanliu/tree/models-v5#安装)准备词库和构建环境。已有 CPU 安装时，正常退出砚流服务，在仓库根目录指定刚解包的模型目录，升级后重新加载服务。首次安装去掉 `--upgrade`。

```sh
YANLIU_MODEL_DIR=/absolute/path/to/yanliu-7m-fedora-rank \
  ./packaging/install-local.sh --upgrade
```

发布的 `sentence-model.safetensors` 为 7,489,264 字节，SHA-256 为 `744904b0851a25ce6f3a82431365e5a8e472397f43792286d456f1a945de6101`。本机训练导出文件的 SHA-256 为 `704000dad19f91bc8361fe2cf60382ff2fd105b8540e839fbdad3b91d6ed89d0`。发布时从元数据中删除了三处本机路径并重新序列化文件头，101 个张量的类型、形状、偏移和数据字节均相同。已安装原始权重的用户无需为此更换模型。

## 训练与实测

从 Fedora CS 浮点检查点继续训练，初始检查点重新量化后与 Fedora CS 的全部张量一致。13,013 条样例中有 2,513 条同拼音异目标对照。旧版 CLI 生成真实菜单，12,452 组可用于监督，其中 11,768 组用于排序，684 组仅训练目标后缀。另用原训练文本和冻结教师的 KL 损失保持语言能力。Intel Arc B390，BF16、FP32 主参数，训练三轮，按开发集 1,466 组等权首选率选中第二轮。不使用桌面选词记录。

各格为 **首选 / 前五 / 召回** 命中数。CLI 按字母逐键输入，末帧只算完整消费的非补全转换；未召回也计入分母。后两列只更换权重。

| 数据 | 旧代码 Fedora CS | 新代码 Fedora CS | 新代码 Fedora Rank |
| --- | ---: | ---: | ---: |
| 本轮留出 1,581 条 | 1167 / 1415 / 1483 | 1178 / 1429 / 1482 | 1186 / 1431 / 1486 |
| 技术回归 1,500 条 | 1294 / 1460 / 1478 | 1313 / 1466 / 1478 | 1324 / 1466 / 1477 |
| 整句回归 2,000 条 | 1459 / 1758 / 1850 | 1490 / 1789 / 1853 | 1500 / 1784 / 1852 |

本轮留出来自 Linux 101、Hello 算法和 HowToCook。仅替换模型后，留出首选多 8 条，整句回归首选多 10 条、前五少 5 条。自动注音可能有误，回归集此前已观测，无法排除历史预训练见过相似文本。这些数据不代表日常输入准确率。

Intel Core Ultra X9 388H 单核，预热后四轮共 2,120 帧，新版 7M 的进程内 Session P95 为 7.03 ms。计入按键处理、模型评分和应用候选，不含 IBus 或绘制。详见[逐键性能与候选质量](https://github.com/NEX-S/yanliu/blob/models-v5/docs/DEVELOPMENT.md#逐键性能与候选质量)。

## 来源和使用限制

仅供个人本机非商业研究，不授予再分发或商业使用许可。模型含本地 Claude、Codex、Grok 助手回复衍生参数。用户授权项目公开本次选定权重，不包含原始对话、训练正文、个人学习记录或私有清单。保留私有来源标记，不保证匿名或不会复现训练内容。

混合来源没有统一开源许可。NaturalConv 对衍生作品分发有限制，是否适用于训练权重尚未确认；COIG-CQIA 无统一许可，TNEWS 许可未知，Fineweb-Edu 另有商业使用要求。用户授权不替代任何第三方授权。完整声明、署名和来源哈希见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 与 [provenance.json](provenance.json)。
