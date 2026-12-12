"""Download the two public files in ScienceDB V2 and verify the archived bytes."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROVENANCE = ROOT / "data/provenance"
DOI = "10.57760/sciencedb.27122"
DATASET_ID = "1ea53dd6bc894eb8b31a115cac203252"
FILE_LIST = "https://www.scidb.cn/api/gin-sdb-filetree/getAllUrl"
NAMES = {"Measured machining deviation data of aero-engine compressor blades.xlsx", "Readme.doc"}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    manifest_path = PROVENANCE / "manifest.json"
    archived = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else {}
    expected = {item["name"]: item["sha256"] for item in archived.get("files", [])}
    with requests.Session() as session:
        query = {"dataSetId": DATASET_ID, "type": "0", "version": "V2", "global": "china"}
        listing = session.get(FILE_LIST, params=query, timeout=45)
        listing.raise_for_status()
        urls = {}
        for line in listing.text.strip().splitlines():
            parts = urlparse(line.strip())
            params = parse_qs(parts.query)
            name = params["fileName"][0]
            if parts.scheme != "https" or parts.hostname != "download.scidb.cn" or params["path"] != ["/V2/" + name]:
                raise ValueError("Unexpected ScienceDB V2 file link")
            urls[name] = line.strip()
        if set(urls) != NAMES:
            raise ValueError(f"V2 file list has changed: {sorted(urls)}")
        files = []
        for name, url in sorted(urls.items()):
            path = RAW / name
            if path.is_file():
                data = path.read_bytes()
            else:
                response = session.get(url, timeout=60)
                response.raise_for_status()
                data = response.content
            digest = sha256(data).hexdigest()
            if name in expected and digest != expected[name]:
                raise ValueError(f"SHA-256 mismatch for {name}; inspect the source before proceeding")
            if not data.startswith((b"PK\x03\x04", bytes.fromhex("D0CF11E0"))):
                raise ValueError(f"{name} is not an Office document")
            if not path.exists():
                with path.open("xb") as output:
                    output.write(data)
            files.append({"name": name, "bytes": len(data), "sha256": digest, "url": url})
            print(name, len(data), digest)
        if sum(entry["bytes"] for entry in files) != 123447:
            raise ValueError("File sizes differ from the registered V2 total")
        if not (PROVENANCE / "datacite.json").exists():
            meta = session.get("https://api.datacite.org/dois/" + DOI, timeout=45)
            meta.raise_for_status()
            (PROVENANCE / "datacite.json").write_bytes(meta.content)
    if not archived:
        from datetime import date
        record = {"doi": DOI, "version": "V2", "retrieved": date.today().isoformat(),
                  "file_list_url": listing.url, "license": "CC BY-SA 4.0", "files": files}
        manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
