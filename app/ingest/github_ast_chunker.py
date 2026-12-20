from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Iterable

import requests
from tree_sitter import Language, Parser
import tree_sitter_javascript as tsjs
import tree_sitter_python as tspy
import tree_sitter_typescript as tsts

SUPPORTED_EXTS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".md": "markdown",
}

SYMBOL_NODE_TYPES = {
    "python": {"function_definition", "class_definition"},
    "javascript": {"function_declaration", "class_declaration", "method_definition"},
    "typescript": {"function_declaration", "class_declaration", "method_definition", "interface_declaration"},
    "tsx": {"function_declaration", "class_declaration", "method_definition", "interface_declaration"},
}


@dataclass
class CodeChunk:
    repo: str
    commit_sha: str
    path: str
    language: str
    symbol_name: str
    start_line: int
    end_line: int
    content: str


def build_parsers() -> dict[str, Parser]:
    langs = {
        "python": Language(tspy.language()),
        "javascript": Language(tsjs.language()),
        "typescript": Language(tsts.language_typescript()),
        "tsx": Language(tsts.language_tsx()),
    }
    parsers: dict[str, Parser] = {}
    for name, lang in langs.items():
        parsers[name] = Parser(lang)
    return parsers


def get_latest_sha(owner: str, repo: str, branch: str = "main", token: str | None = None) -> str:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"https://api.github.com/repos/{owner}/{repo}/branches/{branch}"
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()["commit"]["sha"]


def iter_repo_files(
    owner: str,
    repo: str,
    sha: str,
    token: str | None = None,
    max_files: int = 150,
) -> Iterable[tuple[str, str]]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{sha}?recursive=1"
    resp = requests.get(tree_url, headers=headers, timeout=30)
    resp.raise_for_status()
    tree = resp.json().get("tree", [])

    count = 0
    for item in tree:
        if item.get("type") != "blob":
            continue
        path = item["path"]
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_EXTS:
            continue
        if any(skip in path for skip in ("node_modules/", "dist/", "build/", ".min.", "__pycache__/")):
            continue

        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{sha}/{path}"
        file_resp = requests.get(raw_url, headers=headers, timeout=30)
        if file_resp.status_code != 200:
            continue
        yield path, file_resp.text
        count += 1
        if count >= max_files:
            break


def extract_symbol_name(node, source_bytes: bytes) -> str:
    for child in node.children:
        if child.type in {"identifier", "property_identifier", "type_identifier"}:
            return source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace")
    return node.type


def chunk_file_ast(
    repo_slug: str,
    commit_sha: str,
    path: str,
    content: str,
    parsers: dict[str, Parser],
) -> list[CodeChunk]:
    ext = os.path.splitext(path)[1].lower()
    lang = SUPPORTED_EXTS[ext]
    lines = content.splitlines()

    if lang not in parsers:
        chunks: list[CodeChunk] = []
        step = 60
        for i in range(0, len(lines), step):
            block = "\n".join(lines[i : i + step]).strip()
            if block:
                chunks.append(
                    CodeChunk(
                        repo=repo_slug,
                        commit_sha=commit_sha,
                        path=path,
                        language=lang,
                        symbol_name=f"section_{i // step + 1}",
                        start_line=i + 1,
                        end_line=min(i + step, len(lines)),
                        content=block,
                    )
                )
        return chunks

    source_bytes = content.encode("utf-8", errors="replace")
    tree = parsers[lang].parse(source_bytes)
    target_types = SYMBOL_NODE_TYPES[lang]
    chunks: list[CodeChunk] = []

    def walk(node):
        if node.type in target_types:
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            snippet = "\n".join(lines[start_line - 1 : end_line]).strip()
            if snippet:
                chunks.append(
                    CodeChunk(
                        repo=repo_slug,
                        commit_sha=commit_sha,
                        path=path,
                        language=lang,
                        symbol_name=extract_symbol_name(node, source_bytes),
                        start_line=start_line,
                        end_line=end_line,
                        content=snippet,
                    )
                )
            return
        for child in node.children:
            walk(child)

    walk(tree.root_node)

    if not chunks and content.strip():
        chunks.append(
            CodeChunk(
                repo=repo_slug,
                commit_sha=commit_sha,
                path=path,
                language=lang,
                symbol_name="<module>",
                start_line=1,
                end_line=len(lines),
                content=content.strip(),
            )
        )
    return chunks


def ingest_repo(owner: str, repo: str, branch: str = "main", out_path: str = "data/chunks.jsonl") -> int:
    token = os.getenv("GITHUB_TOKEN")
    sha = get_latest_sha(owner, repo, branch=branch, token=token)
    parsers = build_parsers()
    slug = f"{owner}/{repo}"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    total_chunks = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for path, content in iter_repo_files(owner, repo, sha, token=token):
            for chunk in chunk_file_ast(slug, sha, path, content, parsers):
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                total_chunks += 1

    return total_chunks


if __name__ == "__main__":
    count = ingest_repo("pallets", "itsdangerous", branch="main")
    print(f"Indexed {count} AST chunks into data/chunks.jsonl")
