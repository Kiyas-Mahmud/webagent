# Live deployment review — 2026-09-09

Operational planning only. Checkpoint compatibility PASS remains bound to
ca10c72aad52bf60a5e2c5e8b6c8f9e5a9dd1e1e. No live pilot or timing measurement ran.

## Host findings

The current host is aarch64. aiub is not in the docker group; direct socket
access is denied. sudo -n also fails because this execution session has the
no-new-privileges flag. Existing containers and images therefore remain unknown.
No daemon, permission, package, or running-job changes were made.

The model environment lacks the browser stack. Required browser packages are
browsergym-core 0.14.3, browsergym-webarena 0.14.3, gymnasium 1.0.0,
libwebarena 0.0.4, and playwright 1.44.0. Do not install them into the working
model environment before choosing the browser host and checking compatibility.

## Service deployment

All seven origins are mandatory: Shopping, Shopping Admin, GitLab, Reddit,
Wikipedia, Map, and Homepage. Actual addresses and reset/credential capability
are missing. The existing example maps are not valid live deployment inputs.

Upstream provides website image archives and a separate map backend setup.
The map script includes an x86-64 AWS CLI download, so it is not an unchanged
ARM64 deployment recipe. It also uses unpinned image tags and host-wide setup
operations; do not run it blindly on the training host. Image architecture and
immutable digests still require verification. Its README estimates about
180 GB for map downloads; this is not the total deployment footprint.

Sources inspected (read-only):
- https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md
- https://github.com/web-arena-x/webarena/blob/main/webarena-map-backend-boot-init.yaml

Metadata-only requests to the listed archive.org mirrors failed to establish
artifact sizes: four TLS timeouts and no matching tar/zim entries in the forum
response. See published-download-metadata.json. No large artifact was fetched.

## Concrete implementation sequence

1. Confirm the browser/service host and obtain read-only Docker inventory.
   inspect-browser-host.sh is a syntax-checked read-only helper; it does not
   install, download, launch, reset, or read credentials.
2. Verify architecture, archive/image identities, unpacked/runtime capacity,
   experiment-host network restriction, and all seven services including Map.
3. Export the exact active 50 tasks using real URLs, verify their interface,
   and obtain approved reset/safety inputs. Keep historical and active pilot
   task exclusions unchanged.
4. Wire the actual child bootstrap. browsergym_webarena.py already implements
   BrowserGymWebArenaRuntimeFactory and create_environment_adapter, but
   _load_process_broker_browser_runtime_factory deliberately raises until a
   validated preflight, credential root, resetter, policies, and page publisher
   exist. Bind the child-only sealed evaluator and complete dependency closure.
5. Implement the live harness methods run_registered_operation,
   reset_and_fingerprint, and cleanup_after_collection_failure against those
   real operations. The collector already exists. It requires approved
   ordinary/recovery actions for all six classes, safe injected failures,
   source receipts, reset audit, and deployment-bound inputs before measurement.
   Complete handoff/campaign persistence and replay of the measured bundle.
6. Run the next joint duplicate-assignment/replay job on Kaggle using the
   completed preparation and deployment-bound task export. Preparation need
   not be rerun. Independent success/label review must precede store admission,
   checkpoint-backed embeddings, and train-only threshold calibration.
7. Freeze consistent source/model/environment/memory bindings, rerunning the
   checkpoint gate if the execution commit changes. Pass the separate live
   matched E0–E3 block before dispatching the 260-episode pilot.

No synthetic receipt, guessed service URL, reviewer identity, or fabricated
reset/success evidence can complete these dependencies. The immediate external
input is the intended browser/service host. If an existing server will be used,
provide its address and existing environment location, without secret values.
