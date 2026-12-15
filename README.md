<p align="center">
  <img src="docs/assets/readme-hero.svg" width="100%" alt="砚流 Yanliu · 离线中文拼音输入法">
</p>

<p align="center">
  <strong>砚流 Yanliu</strong> · GNOME 离线中文拼音输入法<br>
  <sub>Context-aware Pinyin for Linux, written in Rust.</sub>
</p>

<p align="center">
  <a href="#安装">试用与安装</a> ·
  <a href="#模型">模型与实测</a> ·
  <a href="docs/USER-GUIDE.md">使用手册</a> ·
  <a href="docs/DEVELOPMENT.md">开发指南</a>
</p>

## 北京，还是背景？

> 明天坐高铁去 `beijing`　→　**北京**<br>
> 我想换个桌面 `beijing`　→　**背景**

同样敲下 `beijing`，只换了前半句，排第一的词就变了。这是[默认模型排好序后的结果](#先在终端试打)，没用个人选词记录。模型文件只有 **4.73 MB**，在本机 CPU 上运行，断网也能用。

### 你开始选词，它就不再挪词

词库先给出候选，模型在后台看前文、调顺序。你不用等它算完。只要开始移动高亮或翻页，迟到的排序结果就不会再把你看中的词挪走。

### 连「砚流」这个名字，也是它现学的

我们用一份空白记录做了次[选词回放](docs/DEVELOPMENT.md#回放个人学习)。第一次打 `yan'liu`，排在最前面的是「淹留」。先选「砚」，剩下的 `liu` 还在，再选「流」。下一次打同样的拼音，「砚流」就排到了第一。重新加载记录后，它还记得。

默认只在本机记下你选的词、对应拼音和次数。按 Enter 提交的原文不记，遇到密码等敏感字段，按键直接交给应用。你可以[查看或清除记录，也可以关闭学习](docs/USER-GUIDE.md#学习)。

## 安装

当前是技术预览版，优先支持 **GNOME / Wayland**，通过 **IBus** 接入桌面。需要 Git、[Rustup](https://rustup.rs/)、C 链接器和 Python 3.11+。首次获取词库、模型和构建依赖需要联网。

<details>
<summary>Debian / Ubuntu 与 Fedora 的系统依赖</summary>

Debian / Ubuntu：

```sh
sudo apt install git build-essential python3 ibus
```

Fedora：

```sh
sudo dnf install git gcc python3 ibus
```

Rustup 按 [rust-toolchain.toml](rust-toolchain.toml) 选择工具链。运行协议测试还需 Python GI 和 IBus typelib，见[验证说明](docs/DEVELOPMENT.md#验证)。

</details>

```sh
git clone https://github.com/NEX-S/yanliu.git
cd yanliu
python3 scripts/fetch_assets.py
```

### 先在终端试打

这一步可选。它和桌面版共用输入核心，不改系统输入源，也不读写桌面选词记录。

```sh
cargo build --locked --release --bin yanliu
model=data/models/sentence-model.safetensors
for context in 明天坐高铁去 我想换个桌面; do
  target/release/yanliu --model "$model" decode beijing --context "$context" |
    awk -v prefix="$context" 'NR == 1 { print prefix $2 }'
done
```

```text
明天坐高铁去北京
我想换个桌面背景
```

想看完整候选，去掉 `|` 和下一行的 `awk`。也可以把 `beijing` 换成 `shijian`，试试「给我一点」「调查这起」「理论与」这三种开头。

### 安装到桌面

在仓库根目录运行：

```sh
./packaging/install-local.sh
```

默认安装到 `~/.local`。**注销并重新登录**，在 **GNOME 设置 → 键盘 → 输入源** 添加「砚流」。切到砚流，输入 `nihao`，按空格选「你好」。

已有 CPU 安装？正常退出砚流服务后运行 `./packaging/install-local.sh --upgrade`，再重新加载服务。默认保留模型、配置和学习记录。用 `--rollback` 可回到上一版资产。详见[升级、回退与卸载](packaging/README.md)。

有 Intel GPU 或 NPU 时，可以[导出与源模型匹配的共享前缀图并安装加速版](packaging/README.md)。加速版与 CPU 使用相同的拼音约束和候选预算；设备须显式指定，无法使用时会报错。

## 使用

| 操作 | 按键 |
| --- | --- |
| 选词 | 空格确认，1–9 选当前页候选 |
| 浏览 | ↑ ↓ 移动，PgUp / PgDn 翻页 |
| 编辑 | ← → 移动，Home / End 到首尾 |
| 提交 | Enter 提交原文，Esc 取消 |
| 切换 | Ctrl + Space 切换中英文 |

支持全拼、简拼、单引号分音节和常见拼写纠错。「安步当车」可以打 `anbudangche`，也可以只打 `abdc`。有常用的人名或项目名，还可以[加到自己的词表](docs/USER-GUIDE.md#用户词表)。

**看前文和记前文是两件事。** 砚流会参考刚刚上屏的内容，以及应用提供的光标前文字。想让它根据不同前文学习你的选词习惯，可以开启[语境学习](docs/USER-GUIDE.md#学习)（`contextual_learning`）。它默认关闭；开启后额外保存本地参数，不保存明文前文或候选日志。参数仍属于私人数据。

## 模型

第一次用，建议保留默认的 **4M**，它处理按键更快。可选的 **7M Fedora Rank** 也能在 CPU 上跑。在同一组 1,581 条样例中，7M 把正确答案排在第一位的次数比 4M 多了 76 次。

| 同版程序实测 | [4M v2](data/model-cards/yanliu-4m-v2/README.md) | [7M Rank](data/model-cards/yanliu-7m-fedora-rank/README.md) |
| --- | ---: | ---: |
| 模型文件 | 4.73 MB | 7.49 MB |
| 逐键耗时 P95 | 4.98 ms | 7.03 ms |
| 首选命中 | 1,110 | 1,186 |
| 前五命中 | 1,386 | 1,431 |

- **速度**：Intel Core Ultra X9 388H 单核，预热后回放 2,120 帧。P95 表示 95% 的帧在这个时间内完成输入处理、模型评分和候选更新。**不含 IBus 和屏幕绘制**，不是按键到上屏的延迟。
- **选词**：样例来自 Linux 101、Hello 算法和 HowToCook，使用自动注音。没找到目标的也算在内。这组数字不能代表日常输入准确率。[查看测试方法和得失](docs/DEVELOPMENT.md#逐键性能与候选质量)

<details>
<summary><strong>试用 7M Fedora Rank</strong> · 仅供个人本机非商业研究</summary>

从 [models-v5 预发布页](https://github.com/NEX-S/yanliu/releases/tag/models-v5) 下载 `yanliu-7m-fedora-rank.tar.gz` 和 `SHA256SUMS` 到同一空目录，在该目录执行：

```sh
sha256sum -c SHA256SUMS && tar -xzf yanliu-7m-fedora-rank.tar.gz
```

回到仓库根目录，将 `model` 设为解包后的绝对路径。已构建 CLI 时，可先试打：

```sh
model=/absolute/path/to/yanliu-7m-fedora-rank
target/release/yanliu --model "$model/sentence-model.safetensors" \
  decode shujujiegou --context 算法与
```

正常退出服务后切换模型，首次安装去掉 `--upgrade`：

```sh
YANLIU_MODEL_DIR="$model" ./packaging/install-local.sh --upgrade
```

7M 含本地助手回复衍生参数。授权公开的是选定权重，不含原始对话或训练正文，不授予再分发或商业使用许可。详见[模型卡](data/model-cards/yanliu-7m-fedora-rank/README.md)。

</details>

## 原理

砚流把选词拆成两个问题：**这串拼音能打出什么？放在这句话里，哪个更合适？**

[解码器](src/decoder.rs)负责切分拼音、查词和组句。[本地模型](src/model.rs)可以沿词库里的读音多找几种组合，和已有候选一起比较。它不会替你续写下一句。补全和纠错会单独标明。

为了让 CPU 少做重复的事，「北京」和「北境」这样的候选会共用「北」的计算结果。逐键输入时，词库和个人偏好都从内存读取，不用每敲一个字母就读一次硬盘。

[Session](src/session.rs) 管这次输入。你多打一个字母、切换窗口，或开始选词，[IBus](src/ibus.rs) 就不会再用旧的排序结果覆盖当前菜单。终端和桌面用同一套逻辑，所以一句打错的拼音就能成为可复现的测试。

[异步排序](docs/DEVELOPMENT.md#输入与异步排序) · [回放个人学习](docs/DEVELOPMENT.md#回放个人学习) · [训练与评估](docs/DEVELOPMENT.md#训练排序模型) · [GPU / NPU 安装](packaging/README.md) · [持续集成](https://github.com/NEX-S/yanliu/actions/workflows/ci.yml)

## 你常纠正哪个词？

欢迎在 [Issues](https://github.com/NEX-S/yanliu/issues) 留下一条**可以公开的例句**，比如：「前面是『来一盘』，输入 `shuijiao`，想选『水饺』，它却排在『睡觉』后面。」

请用虚构的例句代替私人对话，不要上传选词记录、个人词表或密钥。

也可以直接提交一条 [`evaluate` 用例](docs/DEVELOPMENT.md#cli-评估)，例如：

```json
{"context":"来一盘","input":"shuijiao","gold":"水饺"}
```

喜欢砚流，欢迎给项目点个 Star，或把它推荐给也在 Linux 上写中文的朋友。

[开发指南](docs/DEVELOPMENT.md) · [贡献约定](AGENTS.md) · [历史模型](https://github.com/NEX-S/yanliu/releases) · [训练记录](data/training/retrain-v2/README.md)

## 许可

代码采用 [GPL-3.0-or-later](LICENSE)。词库、模型与第三方代码各有使用条件，见[第三方说明](data/THIRD_PARTY.md)和[资产清单](data/manifest.json)。混合来源模型没有统一开源许可。NaturalConv 限制使用和分发，COIG-CQIA、TNEWS 等来源的授权范围仍待核实，详见[来源复核](data/model-cards/SOURCE-REVIEW.md)。
