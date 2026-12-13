#!/usr/bin/env python3
"""Extract Simplified Chinese prose from Debian 13 packages (requires ar and lxml)."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
from urllib.request import urlopen

from lxml import etree


MIRROR = "https://mirrors.ustc.edu.cn/debian/pool/main/"
PACKAGES = {
    "gnome-help": (
        "g/gnome-user-docs/gnome-user-docs_48.2-1_all.deb",
        "94202c324aa65e87820ed0cec8872c1bbe81cfd6f238b8d62ce55a79d8cb6b82", "CC-BY-SA-3.0",
        r"help/zh_CN/gnome-help/([^/]+\.page)",
    ),
    "debian-reference": (
        "d/debian-reference/debian-reference-zh-cn_2.127_all.deb",
        "f47fb957b559c9b693a2ce70005b3d597baa03d703a2e98da511a4fe95b3e0fb", "GPL-2.0-or-later",
        r"doc/debian-reference-common/docs/(ch(?:0[1-9]|1[01])\.zh-cn\.html)",
    ),
    "linux-doc": (
        "l/linux/linux-doc-6.12_6.12.117-1_all.deb",
        "846691055c0a2b13d99bbc0ceace268c050c892e67ceb5d5ad0dc914e2f04acd", "GPL-2.0-only",
        r"doc/linux-doc-6\.12/html/translations/zh_CN/((?:accounting|admin-guide|arch|core-api|"
        r"cpu-freq|driver-api|filesystems|locking|mm|PCI|power|scheduler|sound|userspace-api|virt)/.+\.html)",
    ),
    "libreoffice-help": (
        "libr/libreoffice/libreoffice-help-zh-cn_25.2.3-2+deb13u9_all.deb",
        "501e4812dc533b57c619a992d382be6f23d481973bb7e6c1b9ed5c330a27a63b", "MPL-2.0",
        r"libreoffice/help/zh-CN/text/((?:shared|scalc|schart|sdraw|simpress|swriter)/.+\.html)",
    ),
}


def fetch(output, url, expected):
    path = output / Path(url).name
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path} from {url}")
    if not cached:
        path.write_bytes(data)
    return path


def body_nodes(source, data):
    if source == "gnome-help":
        page = etree.fromstring(data)
        # Mallard renders separators between adjacent menu entries and keys.
        for tag, separator in (("guiseq", " → "), ("keyseq", "+")):
            for seq in page.iter("{*}" + tag):
                for child in seq[:-1]:
                    child.tail = separator
        return page.xpath("//m:p[not(.//m:link[not(node())])]", namespaces={"m": page.nsmap[None]})
    page = etree.HTML(data)
    if source == "linux-doc":
        return page.xpath("//section//p")
    if source == "libreoffice-help":
        # The static HTML contains shortcuts for multiple platforms side by side.
        for variant in page.xpath('//span[@class="switchinline"]/span[not(starts-with(@id,"default"))]'):
            variant.getparent().remove(variant)
        return page.xpath('//p[@class="paragraph" or @class="listitem"]')
    return page.xpath('//div[@class="chapter"]//p')


def paragraphs(source, package, pattern):
    compressed = subprocess.check_output(["ar", "p", package, "data.tar.xz"])
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r|xz") as archive:
        for member in archive:
            match = re.fullmatch(pattern, member.name.removeprefix("./usr/share/"))
            if not match or not member.isfile():
                continue
            for node in body_nodes(source, archive.extractfile(member).read()):
                text = " ".join("".join(node.itertext()).split())
                text = re.sub(r"(?<=[一-鿿，。；！？、]) (?=[一-鿿])| (?=[，。！？；、])", "", text)
                if not text.endswith(("。", "？", "！")):
                    continue
                if re.search(r"[@<>{}]|://|[，。]{2}", text):
                    continue
                han = len(re.findall("[一-鿿]", text))
                if han >= 10 and han >= len(text) * 0.55:
                    yield match[1], text, han


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    os.umask(0o077)
    output.mkdir(parents=True, exist_ok=True)
    documents = bytearray()
    seen = set()
    sources = {}
    for source, (path, sha256, license_id, pattern) in PACKAGES.items():
        url = MIRROR + path
        package = fetch(output, url, sha256)
        groups = set()
        chars = han_chars = count = 0
        for group, text, han in paragraphs(source, package, pattern):
            if text in seen:
                continue
            seen.add(text)
            groups.add(group)
            count += 1
            chars += len(text)
            han_chars += han
            row = {"source": source, "group": group, "text": text}
            documents.extend((json.dumps(row, ensure_ascii=False) + "\n").encode())
        if not count:
            raise ValueError(f"No Chinese paragraphs in {package}")
        sources[source] = {
            "url": url, "sha256": sha256, "license": license_id,
            "copyright": f"usr/share/doc/{package.name.split('_')[0]}/copyright",
            "groups": len(groups), "paragraphs": count, "chars": chars, "han_chars": han_chars,
        }
    (output / "documents.jsonl").write_bytes(documents)
    manifest = {"sources": sources, "documents_sha256": hashlib.sha256(documents).hexdigest()}
    (output / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
