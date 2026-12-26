<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md" lang="en">English</a>
</p>

<p align="center">
  <img src="docs/assets/readme-hero.svg" width="100%" alt="砚流 Yanliu，离线拼音输入法">
</p>

<p align="center">
  <a href="#安装">安装</a> ·
  <a href="#使用">按键</a> ·
  <a href="#模型">模型</a> ·
  <a href="#配置与隐私">配置与隐私</a> ·
  <a href="#开发">开发</a>
</p>

**砚流**是用 Rust 编写的离线中文拼音输入法，通过 IBus 接入 Linux 桌面。技术预览版优先支持 GNOME / Wayland。

## 北京，还是背景？

> 明天坐高铁去 `beijing`　→　**北京**<br>
> 我想换个桌面 `beijing`　→　**背景**

同样的七个字母，换个前文，首选就变了。这两句用的是默认的 4M 模型，没有用到个人选词记录。模型文件只有 4.73 MB，普通 CPU 就能跑。

打字时，词库先给出候选，模型在后台根据前文调整顺序。看到想要的词就可以直接选。只要你开始移动高亮或翻页，迟到的排序结果就不会再把词挪走。

## 安装

需要 Git、Python 3.11 或更高版本、C 链接器和 [rustup](https://rustup.rs/)。桌面输入还需要 IBus。首次下载词库、模型和构建依赖需要联网，装好后可以离线使用。

<details>
<summary>Debian、Ubuntu 和 Fedora 的系统依赖</summary>

Debian / Ubuntu：

```sh
sudo apt install git build-essential python3 ibus
```

Fedora：

```sh
sudo dnf install git gcc python3 ibus
```

另行安装 rustup。进入仓库后，rustup 会按 [rust-toolchain.toml](rust-toolchain.toml) 选择 Rust 版本。

</details>

```sh
git clone https://github.com/NEX-S/yanliu.git
cd yanliu
python3 scripts/fetch_assets.py
```

下载脚本会校验[清单](data/manifest.json)里的文件。以下命令都在仓库根目录运行，除非另有说明。

### 先在终端试打

这一步可选。命令行和桌面共用输入核心，`decode` 不读写桌面选词记录。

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

想看完整候选，试试这条命令。把「给我一点」换成「调查这起」或「理论与」，首选会从「时间」变成「事件」或「实践」。去掉 `--model "$model"` 可以看词库原来的顺序。

```sh
target/release/yanliu --model "$model" decode shijian --context 给我一点
```

### 安装到桌面

首次安装默认使用 CPU 和 4M 模型。要直接用 Intel GPU 或 NPU，先看[加速版安装](#用-intel-gpu-或-npu)。

```sh
./packaging/install-local.sh
```

脚本安装到当前用户的 `~/.local`，无需 `sudo`。**注销并重新登录**，打开 **设置 → 键盘 → 输入源**，添加中文输入法「砚流」。切到砚流，输入 `nihao`，按空格确认「你好」。

<details>
<summary>升级、回退和卸载</summary>

先正常退出砚流服务，等选词记录写入磁盘。按需选下面一项，升级或回退后重新加载服务。

| 操作 | 在仓库根目录运行 |
| --- | --- |
| 升级 CPU 版，保留已安装的模型 | `./packaging/install-local.sh --upgrade` |
| 恢复上一版程序、词库和模型 | `./packaging/install-local.sh --rollback` |
| 卸载当前版本 | `./packaging/uninstall-local.sh` |

回退只交换两版安装文件，设备配置要与目标版本匹配。升级加速版还需指定模型目录和运行库。卸载会删除当前安装目录，请先移出自定义文件，再从 GNOME 移除输入源。配置和学习记录都会保留。详见[安装说明](packaging/README.md)。

</details>

## 使用

拼音显示在候选面板里，`▏` 标出编辑位置。选词前，应用里的正文保持原样。要在终端里敲命令或写代码，可以用 <kbd>Ctrl</kbd> + <kbd>Space</kbd> 切到英文模式。

| 操作 | 按键 |
| --- | --- |
| 确认高亮候选 / 选择当前页的词 | 空格 / `1`–`9` |
| 移动高亮 | `↑` `↓` 或 `Ctrl+H` `Ctrl+L` |
| 上一页 / 下一页 | `PgUp` `PgDn` 或 `Ctrl+K` `Ctrl+J` |
| 移动拼音光标 / 跳到首尾 | `←` `→` / `Home` `End` |
| 删除光标前 / 后的字母 | `Backspace` / `Delete` |
| 保留大小写提交原文 / 取消输入 | `Enter` / `Esc` |
| 切换中英文，先提交未完成的原文 | `Ctrl+Space` |

- **简拼**：打「安步当车」可以输入 `anbudangche`，也可以只敲 `abdc`。
- **分音节**：`xi'an` 明确分成 `xi` 和 `an`。翻找生僻字时，输入完整音节，例如 `da`，再翻页找「龘」。
- **补全和纠错**：输入 `buxiangxi` 时，「不想洗」是完整转换，「不相信」还差一个 `n`。面板会标明补全、漏键、邻键和字母换位等情况。

### 让砚流记住「砚流」

用一份空白记录输入 `yan'liu`，默认首选是「淹留」。先选「砚」，面板里就只剩 `liu`；再选「流」。下次打同样的拼音，「砚流」就排到了第一。重新加载记录后，它仍是首选。这个例子可以用[隔离的选词回放](docs/DEVELOPMENT.md#回放个人学习)复现。

常用的人名和项目名也可以直接写进[用户词表](docs/USER-GUIDE.md#用户词表)。词表由你维护，清除学习记录不会删除词表。

## 模型

默认的 **4M** 占用较小。**7M Fedora Rank** 在[同一组 1,581 条案例](docs/DEVELOPMENT.md#逐键性能与候选质量)里比 4M 多了 76 次首选命中，CPU 评分耗时也更长。经常写技术文档，可以试试 **13M v6**。它的训练语料包含 Linux 手册、开发文档和词典，发布包还附带 Intel GPU 和 NPU 可以直接加载的推理图。

| 模型 | 权重大小 | 获取方式 |
| --- | ---: | --- |
| [4M v2](data/model-cards/yanliu-4m-v2/README.md) | 4.73 MB | `fetch_assets.py` 默认下载 |
| [7M Fedora Rank](data/model-cards/yanliu-7m-fedora-rank/README.md) | 7.49 MB | [models-v5](https://github.com/NEX-S/yanliu/releases/tag/models-v5) |
| [13M v6](https://github.com/NEX-S/yanliu/releases/tag/models-v6) | 13.32 MB | [模型包，21.9 MB](https://github.com/NEX-S/yanliu/releases/download/models-v6/yanliu-13m-v6.tar.gz) · [校验文件](https://github.com/NEX-S/yanliu/releases/download/models-v6/SHA256SUMS) |

<details>
<summary>实测：候选命中、响应时间和常驻内存</summary>

下表记录了 [07909fd](https://github.com/NEX-S/yanliu/commit/07909fd99023504ed7bcb5f0003e71f8708676b0) 在 Intel Core Ultra X9 388H 上的实测结果。两列的模型和设备都不同，差异不能单独归因于 NPU。

| 指标 | CPU · 4M | NPU · 13M |
| --- | ---: | ---: |
| 首选命中 / 6,364 | 4,771 | 5,327 |
| 前五命中 / 6,364 | 5,772 | 6,037 |
| 候选表内命中 / 6,364 | 6,001 | 6,142 |
| 首批候选 P95 | 1.72 ms | 1.77 ms |
| 最后一次按键到候选更新 P95 | 21.89 ms | 13.12 ms |
| 预热后进程内存（RSS） | 84.8 MiB | 123.5 MiB |

**候选**：用 CLI 回放 1,283 条 Python / Django 案例、1,581 条混合案例、1,500 条计算机领域案例和 2,000 条整句。只有目标词匹配整串输入且不属于补全才算命中，没出现在列表里的也算未命中。这些样例此前已用于回归测试，自动注音可能有误，来源也可能和训练语料重叠，不能当成日常输入准确率。

**响应时间**：在私有 IBus 会话里，每种配置记录了 1,980 次按键到收到首批候选信号的耗时。其中有 100 次输入在最后一键后发生了重排，单独统计从最后一键到收到更新信号的时间。P95 表示 95% 的样本不超过该值，不含屏幕绘制。RSS 包含词库和运行库，因此比权重文件大。

[4M 与 7M 的 CPU 回放](docs/DEVELOPMENT.md#逐键性能与候选质量) · [13M 训练与验证](https://github.com/NEX-S/yanliu/releases/tag/models-v6)

</details>

### 换用 13M

将模型包和 `SHA256SUMS` 放进同一个空目录，在该目录校验、解包。后续命令请在同一个终端执行，这样就能沿用 `model_dir`。

```sh
sha256sum -c SHA256SUMS && tar -xzf yanliu-13m-v6.tar.gz
model_dir="$PWD/yanliu-13m-v6"
```

回到仓库根目录，先用 CPU 试打。用 7M 时，按 [7M 模型卡](data/model-cards/yanliu-7m-fedora-rank/README.md)解包，把 `model_dir` 改成对应目录即可。

```sh
cargo build --locked --release --bin yanliu
target/release/yanliu --model "$model_dir/sentence-model.safetensors" \
  decode xian --context 我去
```

要在桌面上使用这份模型，先正常退出砚流服务，再运行下面的命令，最后重新加载服务。首次安装去掉 `--upgrade`。

```sh
YANLIU_MODEL_DIR="$model_dir" ./packaging/install-local.sh --upgrade
```

### 用 Intel GPU 或 NPU

先[解包 13M](#换用-13m)，设置好 `model_dir`。包里有匹配的推理图，还需要设备驱动、访问权限和 OpenVINO 运行库。这里以 NPU 为例，用 GPU 时把两处 `npu` 改为 `gpu`。

第一条命令为 x86-64 Linux 下载运行库，只需执行一次。若已有同版本运行库，直接用它的目录替换 `.cache/yanliu-openvino`，从第二条开始。

```sh
python3 scripts/prepare_accelerator_runtime.py .cache/yanliu-openvino
cargo build --locked --release --features ibus,accelerator --bins
target/release/yanliu --model "$model_dir/sentence-model.safetensors" \
  --device npu --runtime-dir .cache/yanliu-openvino decode xian --context 我去
```

确认命令行能正确输出「西安」后，首次安装用：

```sh
YANLIU_DEVICE=npu \
YANLIU_MODEL_DIR="$model_dir" \
YANLIU_ACCELERATOR_RUNTIME_DIR="$PWD/.cache/yanliu-openvino" \
  ./packaging/install-local.sh
```

**从 CPU 版升级**：先退出服务，编辑[配置文件](#配置与隐私)。将 `device` 设为 `npu` 或 `gpu`，将 `runtime_dir` 设为安装后的目录，例如 `/home/alice/.local/share/yanliu/runtime`，把 `alice` 换成你的用户名。给上面的安装命令加上 `--upgrade`，完成后重新加载服务。

`YANLIU_ACCELERATOR_RUNTIME_DIR` 指向安装器复制文件的来源。服务读取的是 `runtime_dir`。设备不可用时会报错，不自动改用 CPU。NPU 使用设备默认精度，分数接近的词可能和 CPU 排序不同。详见[其他模型的导出与设备配置](packaging/README.md)。

## 配置与隐私

砚流在启动时读取 `~/.config/yanliu/config.json`。保留安装器生成的 `data_dir`，以下示例按需选用，修改后重启服务。相对路径从配置文件所在目录算起，路径中的 `~` 和环境变量不会展开。

- `"learning_enabled": false` 关闭默认启用的选词学习。砚流不再读写个人偏好，已有记录仍然保留。
- `"contextual_learning": true` 开启语境学习。同一串拼音出现在不同的句子里，砚流可以分别记住你的选择。这项功能默认关闭，需要保留选词学习。
- `"user_dictionary": "my.dict.yaml"` 加载配置文件旁的 UTF-8 词表。默认不加载个人词表。

**前文**来自应用提供的光标前文字和刚刚上屏的内容。即使关闭学习，模型仍可参考这些文字排序。应用标明为密码、PIN 或敏感输入的字段直接透传按键，不采集前文，也不学习。

**选词记录**默认保存在 `~/.local/state/yanliu/learning.json`，只记明确选择的拼音、文字和次数，最多 4,096 条。按 Enter 提交的原文和未输入的补全部分不记。开启语境学习后，文件里还会保存个人模型参数，不保存明文前文或候选日志。参数也可能包含私人信息。学习文件只接受当前 JSON 对象格式；旧格式或损坏内容会报错，不自动迁移或覆盖。

若设置了绝对路径的 `XDG_CONFIG_HOME` 或 `XDG_STATE_HOME`，配置和学习记录分别以它们为根目录。[配置参考](docs/USER-GUIDE.md#配置) · [查看和清除选词记录](docs/USER-GUIDE.md#学习)

<details>
<summary>常见问题：找不到输入源、配置没生效、词库缺失</summary>

- **找不到「砚流」**：确认安装时没有用 `sudo`。脚本会写入 `~/.config/environment.d/60-yanliu.conf`，注销整个桌面会话再登录，IBus 才能找到新组件。
- **配置没生效**：服务只在启动时读取配置。检查字段拼写和路径；切回 CPU 时请移除 `runtime_dir`。终端的 `decode` 不读取桌面配置，试打时要显式指定 `--model`。
- **提示缺少文件**：在仓库根目录运行 `python3 scripts/fetch_assets.py --verify-only` 检查默认资源。缺失或校验不符时，联网运行 `python3 scripts/fetch_assets.py` 重新获取。

</details>

## 开发

[解码器](src/decoder.rs)按词库读音切分拼音、组合候选。[模型](src/model.rs)可以沿有效读音补找少量组合，再用前文给候选排序。「北京」和「北境」会复用「北」的计算结果。它只为已经输入的拼音找词，不续写后文。

[Session](src/session.rs) 管理输入、光标和选词。[IBus](src/ibus.rs) 先显示词库结果，再把当前输入交给后台排序。输入变化、焦点切换或用户开始浏览时，旧结果失效。[异步排序的实现](docs/DEVELOPMENT.md#输入与异步排序)

### 遇到不合适的首选

例如，打完「来一盘」再输入 `shuijiao`，你想选「水饺」，默认的 4M 模型却把「睡觉」排在了前面。用一行 JSON 就能复现：

```sh
printf '%s\n' '{"context":"来一盘","input":"shuijiao","gold":"水饺"}' |
  target/release/yanliu --model data/models/sentence-model.safetensors \
    evaluate --data -
```

在 [Issues](https://github.com/NEX-S/yanliu/issues) 里附上这行样例、实际首选、模型版本和设备即可。请用可以公开的例句，别贴私人对话、词表或学习记录。

[使用手册](docs/USER-GUIDE.md) · [评测数据](data/eval/README.md) · [训练模型](docs/DEVELOPMENT.md#训练排序模型) · [本地验证](docs/DEVELOPMENT.md#验证) · [贡献约定](AGENTS.md) · [CI](https://github.com/NEX-S/yanliu/actions/workflows/ci.yml)

## 许可

代码采用 [GPL-3.0-or-later](LICENSE)。词库、模型和第三方代码各有使用条件，见[第三方说明](data/THIRD_PARTY.md)和[来源复核](data/model-cards/SOURCE-REVIEW.md)。

混合来源模型没有统一的开源许可。7M Fedora Rank 和 13M v6 含本地助手回复衍生参数，仅供个人本机非商业研究；发布包不含原始对话或训练正文。下载不代表获得再分发或商用许可，请查看各包的 `LICENSE`、`NOTICE` 和 `provenance.json`。
