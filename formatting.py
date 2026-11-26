"""Helper murni (tanpa dependensi Telegram) untuk memformat balasan model."""
import html
import re

_FENCE = re.compile(r"```[^\n`]*\n?(.*?)```", re.S)
_INLINE = re.compile(r"`([^`\n]+)`")
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_LIST_LINE = re.compile(r"^\s*([-*•+]|\d+[.)])\s", re.M)


def strip_think(text: str) -> str:
    """Buang blok <think>...</think> yang kadang ikut keluar dari model reasoning."""
    text = _THINK.sub("", text or "")
    if "<think>" in text.lower() and "</think>" not in text.lower():
        text = re.split(r"<think>", text, flags=re.I)[0]
    return text.strip()


def md_to_html(text: str) -> str:
    """Ubah Markdown ringan ala LLM menjadi HTML yang didukung Telegram (aman dari karakter < > &)."""
    text = text.replace("\x00", "")
    stash: list[str] = []

    def keep(html_snippet: str) -> str:
        stash.append(html_snippet)
        return f"\x00{len(stash) - 1}\x00"

    text = _FENCE.sub(
        lambda m: keep("<pre>" + html.escape(m.group(1).strip("\n"), quote=False) + "</pre>"), text
    )
    text = _INLINE.sub(lambda m: keep("<code>" + html.escape(m.group(1), quote=False) + "</code>"), text)
    text = html.escape(text, quote=False)

    text = re.sub(r"^\s*([-*_])\1{2,}\s*$", "──────────", text, flags=re.M)
    text = re.sub(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", r"<b>\1</b>", text, flags=re.M)
    text = re.sub(r"^(\s*)[-*+]\s+", r"\1• ", text, flags=re.M)
    text = re.sub(
        r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)",
        lambda m: f'<a href="{m.group(2).replace(chr(34), "%22")}">{m.group(1)}</a>',
        text,
    )
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", r"<b>\1</b>", text)
    text = re.sub(r"~~(?=\S)(.+?)(?<=\S)~~", r"<s>\1</s>", text)
    text = re.sub(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])", r"<i>\1</i>", text)

    return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], text)


def split_text(text: str, limit: int = 3800) -> list[str]:
    """Potong teks panjang di batas paragraf/baris/kata, dan jaga blok kode ``` tidak terputus."""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    reopen = False
    while True:
        if len(text) <= limit:
            part, text = text, ""
        else:
            cut = text.rfind("\n\n", 0, limit)
            if cut < limit // 2:
                cut = text.rfind("\n", 0, limit)
            if cut < limit // 2:
                cut = text.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            part, text = text[:cut].rstrip(), text[cut:].lstrip()
        if reopen:
            part = "```\n" + part
        if part.count("```") % 2 == 1:
            part += "\n```"
            reopen = True
        else:
            reopen = False
        if part.strip():
            chunks.append(part)
        if not text:
            return chunks


def humanize_parts(text: str, max_parts: int = 4, max_len: int = 1200) -> list[str]:
    """Obrolan santai dipecah per paragraf supaya terasa seperti chat sungguhan.
    Jawaban panjang/teknis (kode, daftar, heading) tetap satu pesan."""
    text = text.strip()
    if (
        len(text) > max_len
        or "```" in text
        or _LIST_LINE.search(text)
        or re.search(r"^\s{0,3}#", text, re.M)
        or "\n\n" not in text
    ):
        return [text]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) > max_parts:
        paras = paras[: max_parts - 1] + ["\n\n".join(paras[max_parts - 1 :])]
    return paras
