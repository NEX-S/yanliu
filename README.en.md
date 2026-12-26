<p align="center">
  <a href="README.md" lang="zh-CN">简体中文</a> · <strong>English</strong>
</p>

<p align="center">
  <img src="docs/assets/readme-hero.svg" width="100%" alt="Yanliu (砚流), an offline Pinyin input method">
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#typing">Typing</a> ·
  <a href="#models">Models</a> ·
  <a href="#settings-and-privacy">Privacy</a> ·
  <a href="#development">Code</a>
</p>

**Yanliu** (砚流) is an offline Chinese Pinyin input method for Linux. It’s written in Rust and connects to the desktop through IBus. This technical preview targets GNOME on Wayland.

## Beijing or background?

> 明天坐高铁去 `beijing` → **北京** · I’m taking the high-speed train to **Beijing** tomorrow.<br>
> 我想换个桌面 `beijing` → **背景** · I’d like to change my desktop **background**.

The same seven keystrokes bring up different words depending on what came before. Both examples use the default 4M model with no saved preferences. It’s a 4.73 MB file and runs on the CPU.

As you type, Yanliu lists dictionary matches right away, then ranks them in context. You can pick a word as soon as it appears. Once you move the highlight or turn the page, Yanliu stops rearranging the list.

## Installation

You’ll need Git, Python 3.11 or later, a C linker, and [rustup](https://rustup.rs/). Desktop input also requires IBus. The first build needs internet access to fetch the dictionaries, model, and build dependencies. Typing works offline.

<details>
<summary>System packages for Debian, Ubuntu, and Fedora</summary>

Debian / Ubuntu:

```sh
sudo apt install git build-essential python3 ibus
```

Fedora:

```sh
sudo dnf install git gcc python3 ibus
```

Install rustup separately. It picks up the pinned Rust version from [rust-toolchain.toml](rust-toolchain.toml).

</details>

```sh
git clone https://github.com/NEX-S/yanliu.git
cd yanliu
python3 scripts/fetch_assets.py
```

The download script verifies files against the [asset manifest](data/manifest.json). Run the remaining commands from the repository root unless noted otherwise.

### Try it in a terminal

This step is optional. The CLI and the desktop service share the same input engine. The `decode` command neither reads nor writes your desktop preferences.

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

To see the full list, try the command below. With 给我一点 (“give me a little”), the first choice is 时间 (“time”). Change the context to 调查这起 (“investigate this”) for 事件 (“incident”), or 理论与 (“theory and”) for 实践 (“practice”). Omit `--model "$model"` to see the dictionary order.

```sh
target/release/yanliu --model "$model" decode shijian --context 给我一点
```

### Install on GNOME

A fresh install uses the CPU and the 4M model. For an Intel GPU or NPU, follow the [accelerator instructions](#intel-gpu-or-npu) instead.

```sh
./packaging/install-local.sh
```

The script installs under `~/.local` for your account. Run it without `sudo`. **Log out and back in**, then open **Settings → Keyboard → Input Sources**. Add **砚流** under Chinese. Switch to it, type `nihao`, and press Space to enter 你好 (“hello”).

<details>
<summary>Upgrade, roll back, or uninstall</summary>

Stop the Yanliu service cleanly so it can save your latest selections. Choose one of the following commands. Restart the service after an upgrade or rollback.

| Task | Command |
| --- | --- |
| Upgrade the CPU build and keep the installed model | `./packaging/install-local.sh --upgrade` |
| Restore the previous service, dictionaries, and model | `./packaging/install-local.sh --rollback` |
| Uninstall the current version | `./packaging/uninstall-local.sh` |

Rollback swaps the two installations. Your device settings must match the version you restore. An accelerator upgrade also needs the model and runtime directories. Uninstall removes the current installation directory, so move any custom files out first. Remove the input source in GNOME separately. Your settings and learned preferences are preserved. See the [packaging guide](packaging/README.md) (Chinese).

</details>

## Typing

The candidate panel shows your Pinyin with `▏` marking the cursor. The application text stays in place while you edit. For shell commands or code, press <kbd>Ctrl</kbd> + <kbd>Space</kbd> to switch to English.

| Action | Keys |
| --- | --- |
| Accept the highlighted word / choose by number | Space / `1`–`9` on the current page |
| Move the highlight | `↑` `↓` or `Ctrl+H` `Ctrl+L` |
| Previous / next page | `PgUp` `PgDn` or `Ctrl+K` `Ctrl+J` |
| Move the Pinyin cursor / jump to either end | `←` `→` / `Home` `End` |
| Delete before / after the cursor | `Backspace` / `Delete` |
| Enter the original text with its casing / cancel | `Enter` / `Esc` |
| Switch languages, committing any pending text as typed | `Ctrl+Space` |

- **Initials.** Type `anbudangche` or just `abdc` for 安步当车 (“to walk rather than ride”).
- **Syllable breaks.** Type `xi'an` to separate `xi` from `an`. To find rare characters, type a full syllable such as `da` and page through the results for 龘.
- **Completions and typos.** For `buxiangxi`, 不想洗 (“don’t want to wash”) matches what you typed. 不相信 (“don’t believe”) needs one more `n`. The panel labels completions and corrections for missing, adjacent, or transposed letters.

### Teaching Yanliu its name

With an empty history, `yan'liu` brings up 淹留 (“to linger”) first. Pick 砚 (“inkstone”). Yanliu keeps `liu` in the panel so you can choose 流 (“flow”). Type the same Pinyin again and 砚流 comes first, even after reloading the saved preferences. You can [replay the selections](docs/DEVELOPMENT.md#回放个人学习) in an isolated directory.

For names and project terms, you can also keep a [personal dictionary](docs/USER-GUIDE.md#用户词表). Clearing learned preferences leaves that file intact.

## Models

The default **4M** has the smallest footprint. On a [set of 1,581 examples](docs/DEVELOPMENT.md#逐键性能与候选质量), **7M Fedora Rank** put the intended word first 76 more times than 4M, but took longer to score candidates on the CPU. If you write technical Chinese, try **13M v6**. Its training data includes Linux manuals, developer documentation, and dictionaries. The download includes a ready-to-use inference graph for Intel GPUs and NPUs.

| Model | Weights | Where to get it |
| --- | ---: | --- |
| [4M v2](data/model-cards/yanliu-4m-v2/README.md) | 4.73 MB | Default in `fetch_assets.py` |
| [7M Fedora Rank](data/model-cards/yanliu-7m-fedora-rank/README.md) | 7.49 MB | [models-v5](https://github.com/NEX-S/yanliu/releases/tag/models-v5) |
| [13M v6](https://github.com/NEX-S/yanliu/releases/tag/models-v6) | 13.32 MB | [Archive, 21.9 MB](https://github.com/NEX-S/yanliu/releases/download/models-v6/yanliu-13m-v6.tar.gz) · [Checksums](https://github.com/NEX-S/yanliu/releases/download/models-v6/SHA256SUMS) |

<details>
<summary>Benchmarks: candidate ranking, latency, and memory</summary>

These results use [07909fd](https://github.com/NEX-S/yanliu/commit/07909fd99023504ed7bcb5f0003e71f8708676b0) on an Intel Core Ultra X9 388H. Both the model and the device change between columns, so these figures don’t isolate the effect of the NPU.

| Metric | CPU · 4M | NPU · 13M |
| --- | ---: | ---: |
| First choice / 6,364 | 4,771 | 5,327 |
| In the top five / 6,364 | 5,772 | 6,037 |
| Anywhere in the list / 6,364 | 6,001 | 6,142 |
| First candidates, P95 | 1.72 ms | 1.77 ms |
| Final key to reordered list, P95 | 21.89 ms | 13.12 ms |
| Warm process memory (RSS) | 84.8 MiB | 123.5 MiB |

**Ranking.** The CLI replayed 1,283 Python and Django cases, 1,581 mixed examples, 1,500 computing examples, and 2,000 full sentences. A hit must use all the input and can’t be a completion. Missing candidates count as misses. We’ve used these examples in earlier regression tests. The automatically generated Pinyin can be wrong, and some sources may overlap with the training data. The figures don’t measure everyday typing accuracy.

**Latency.** We recorded 1,980 key events per configuration in a private IBus session. For the 100 inputs where the list changed order after the final keystroke, we timed that update separately. Timing ends when the candidate signal arrives, before screen rendering. P95 means 95% of samples took at most that long. RSS includes the dictionaries and runtime as well as the model.

[4M and 7M on CPU](docs/DEVELOPMENT.md#逐键性能与候选质量) · [13M training and evaluation](https://github.com/NEX-S/yanliu/releases/tag/models-v6)

</details>

### Try the 13M model

Save the archive and `SHA256SUMS` in the same empty directory. Run these commands there, then keep using the same terminal so `model_dir` stays set.

```sh
sha256sum -c SHA256SUMS && tar -xzf yanliu-13m-v6.tar.gz
model_dir="$PWD/yanliu-13m-v6"
```

Return to the repository root and try the model on the CPU. For 7M, verify and extract `yanliu-7m-fedora-rank.tar.gz` with the checksums from [models-v5](https://github.com/NEX-S/yanliu/releases/tag/models-v5). Set `model_dir` to the extracted `yanliu-7m-fedora-rank` directory instead.

```sh
cargo build --locked --release --bin yanliu
target/release/yanliu --model "$model_dir/sentence-model.safetensors" \
  decode xian --context 我去
```

To use this model on the desktop, stop the CPU service, run the following command, then start the service again. Omit `--upgrade` on a fresh install.

```sh
YANLIU_MODEL_DIR="$model_dir" ./packaging/install-local.sh --upgrade
```

### Intel GPU or NPU

[Extract the 13M archive](#try-the-13m-model) and set `model_dir` first. The archive includes the matching graph. You’ll also need the device driver, permission to use the device, and the OpenVINO runtime. For a GPU, change both occurrences of `npu` below to `gpu`.

The first command downloads the runtime for x86-64 Linux. Run it once. If you already have the same runtime, substitute its location for `.cache/yanliu-openvino` and start with the second command.

```sh
python3 scripts/prepare_accelerator_runtime.py .cache/yanliu-openvino
cargo build --locked --release --features ibus,accelerator --bins
target/release/yanliu --model "$model_dir/sentence-model.safetensors" \
  --device npu --runtime-dir .cache/yanliu-openvino decode xian --context 我去
```

If the first result is 西安 (Xi’an), you can install the service. For a fresh install:

```sh
YANLIU_DEVICE=npu \
YANLIU_MODEL_DIR="$model_dir" \
YANLIU_ACCELERATOR_RUNTIME_DIR="$PWD/.cache/yanliu-openvino" \
  ./packaging/install-local.sh
```

**Upgrading from CPU.** Stop the service and edit the [configuration file](#settings-and-privacy). Set `device` to `npu` or `gpu` and `runtime_dir` to the installed directory, for example `/home/alice/.local/share/yanliu/runtime` with your username in place of `alice`. Add `--upgrade` to the install command above. Restart the service when it finishes.

The installer copies files from `YANLIU_ACCELERATOR_RUNTIME_DIR`. The service loads them from `runtime_dir`. If the device fails, Yanliu reports an error instead of switching to the CPU. The NPU uses its default precision, so close scores can produce a different order than on the CPU. See [exporting other models and configuring devices](packaging/README.md) (Chinese).

## Settings and privacy

The installed service reads `~/.config/yanliu/config.json` at startup. Keep the installer’s `data_dir` and add the fields you need. Restart the service to apply changes. Relative paths start at the config directory. Yanliu doesn’t expand `~` or environment variables in paths.

- `"learning_enabled": false` turns off learning, which is on by default. Yanliu stops reading and writing saved preferences but keeps the file.
- `"contextual_learning": true` lets Yanliu learn different choices for the same Pinyin in different contexts. This option is off by default and requires learning to be enabled.
- `"user_dictionary": "my.dict.yaml"` loads a UTF-8 word list next to the configuration file. By default, Yanliu loads no personal dictionary.

**Context.** Yanliu uses text the application supplies from before the cursor, along with text you just entered. It can still rank by context with learning off. When the application marks a field as a password, PIN, or sensitive input, Yanliu passes keys through without collecting context or learning.

**Saved preferences.** By default, `~/.local/state/yanliu/learning.json` holds up to 4,096 entries: the Pinyin you used, the text you chose, and a count. It excludes raw text committed with Enter and untyped completions. Contextual learning adds personal model parameters to the file. Yanliu saves no plain-text context or candidate logs, but the parameters can still carry private information. Only the current JSON object format is accepted; older formats or damaged files are rejected without automatic migration or overwrite.

Absolute `XDG_CONFIG_HOME` and `XDG_STATE_HOME` paths override the default configuration and state roots. [Configuration reference](docs/USER-GUIDE.md#配置) · [Inspect or clear preferences](docs/USER-GUIDE.md#学习) (Chinese)

<details>
<summary>Troubleshooting: missing input source, settings, or files</summary>

- **Yanliu is missing from Input Sources.** Check that you installed it as your own user, without `sudo`. The installer writes `~/.config/environment.d/60-yanliu.conf`. Log out of the desktop session and back in so IBus can find the component.
- **Settings didn’t take effect.** Restart the service and check the field names and paths. Remove `runtime_dir` when switching back to the CPU. The CLI ignores desktop settings, so pass `--model` explicitly when testing with `decode`.
- **Missing files.** From the repository root, run `python3 scripts/fetch_assets.py --verify-only` to check the default assets. Run `python3 scripts/fetch_assets.py` with a network connection to replace missing or mismatched files.

</details>

## Development

The [decoder](src/decoder.rs) splits Pinyin into syllables and builds candidates from dictionary readings. The [model](src/model.rs) searches a few more combinations along valid readings, then ranks them in context. Candidates such as 北京 and 北境 share the computation for 北. The search covers the Pinyin you typed and doesn’t predict the rest of your sentence.

[Session](src/session.rs) tracks the input, cursor, and selections. [IBus](src/ibus.rs) publishes dictionary results before sending a snapshot for background ranking. Edits, focus changes, and candidate navigation invalidate older results. [How asynchronous ranking works](docs/DEVELOPMENT.md#输入与异步排序)

### Report a ranking problem

After 来一盘 (“a plate of”), type `shuijiao`. The default 4M model puts 睡觉 (“sleep”) ahead of 水饺 (“dumplings”). To reproduce it, pass this example to the CLI:

```sh
printf '%s\n' '{"context":"来一盘","input":"shuijiao","gold":"水饺"}' |
  target/release/yanliu --model data/models/sentence-model.safetensors \
    evaluate --data -
```

In an [issue](https://github.com/NEX-S/yanliu/issues), include the example, the actual first choice, your model version, and the device. Use a sentence you can share publicly. Keep private conversations, dictionaries, and learning records out of reports.

[User guide](docs/USER-GUIDE.md) · [Evaluation data](data/eval/README.md) · [Model training](docs/DEVELOPMENT.md#训练排序模型) · [Local checks](docs/DEVELOPMENT.md#验证) · [Contributing](AGENTS.md) · [CI](https://github.com/NEX-S/yanliu/actions/workflows/ci.yml)

## License

The code is licensed under [GPL-3.0-or-later](LICENSE). Dictionaries, models, and third-party code have their own terms. See [third-party notices](data/THIRD_PARTY.md) and the [source review](data/model-cards/SOURCE-REVIEW.md).

The models have no single open-source license. The 7M Fedora Rank and 13M v6 weights include parameters learned from local assistant responses. They’re for personal, noncommercial research on your own machine. The archives exclude raw conversations and training text. Downloading a model grants no right to redistribute it or use it commercially. See the `LICENSE`, `NOTICE`, and `provenance.json` in each archive.
