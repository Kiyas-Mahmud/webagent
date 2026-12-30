# WebArena ARM64 and storage review — 2026-09-09

Outcome: the four official website images are linux/amd64. They cannot execute natively on GB10 ARM64. Docker itself is working.

| Artifact | Download GB (decimal) | Architecture/status |
|---|---:|---|
| shopping | 67.58 | linux/amd64 |
| admin | 9.64 | linux/amd64 |
| forum | 53.44 | linux/amd64 |
| gitlab | 77.76 | linux/amd64 |
| Wikipedia | 95.20 | ZIM data; ARM64 Kiwix image available |
| osm_tile_server.tar | 41.28 | Data compatibility not live-tested |
| nominatim_volumes.tar | 124.77 | Data compatibility not live-tested |
| osm_dump.tar | 1.88 | Data compatibility not live-tested |
| osrm_routing.tar | 21.28 | Data compatibility not live-tested |

Total listed download: 492.82 GB. Archive retention plus one unpacked copy of each tar is approximately 890.44 GB, before Docker image bookkeeping, writable layers, database growth, reset clones, frontend files, and extra image pulls. About 3.35 TiB is currently free. This is a planning estimate, not a measured installed footprint.

Method: official upstream Google Drive archives were inspected with bounded HTTP range requests. The final scanner handles PAX extended size headers, skips layer payloads, and binds manifest.json to each image configuration and its architecture. Config SHA-256 matches the selected config filename. The complete archives have not been downloaded or hashed. Earlier scanner attempts were superseded by the PAX-aware results.

Map archives are reachable at the canonical S3 bucket endpoint. Prefixes show PostgreSQL volume data and preprocessed OSRM routing data; compatibility with the selected server versions and ARM64 must be tested on isolated copies. ARM64 image manifests alone do not prove data compatibility.

Official source listing: https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md

Evidence: official-archive-summary.json, each *-archive-inventory.json, drive-probes.json, resolved-endpoint-probes.json, wikipedia-size.json, capacity-summary.json. No full image/data pull, service launch, Gold read, or task execution was performed.

Next: prefer an available x86-64 host for the unchanged website images while retaining GB10 inference. If only GB10 is available, investigate an isolated AMD64 emulation route first, then validate services, resets, and measured latency before pilot approval. No CPU-architecture substitution, image rebuild, emulation installation, or benchmark data conversion was silently applied.
