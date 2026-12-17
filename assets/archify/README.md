# Kelpflux Architecture

Current deliverables:

- `kubernetes-resource-view.svg`: primary large-resource-glyph diagram.
- `kubernetes-resource-view.png`: 3600x2380 diagram-only raster, 64px icons at 1x.
- `kelpflux.html`: standalone interactive Traditional Chinese diagram.
- `kelpflux-resources.svg`: current vector export with official resource icons.
- `kelpflux-resources.png`: current diagram-only raster export.
- `candidate.json`: editable native Archify specification.
- `release-review-1/kelpflux.finalize-summary.json`: current passing receipt.
- `release-review-1/kelpflux.browser-check.json`: current browser receipt.
- `resources-visual/`: current automated browser captures and receipt.
- `resources-offline.png`: full-page screenshot with HTTP(S) blocked.
- `resource-inventory.json`: merged Helm resource names/kinds, without values.
- `icons/`: pinned official Kubernetes resource PNGs, hashes, attribution.

Repository evidence is pinned to `9f759febe4320595344e745a4956be50cfa28d11`;
48 source ranges were verified by Archify. The diagram describes the designed
system, not the current installed state of the host. Profile distinctions and
optional activation are documented in the diagram cards.

Archify is pinned to `694919b8b402137380e97b4f65f0f9ae244cf622`.
All invocations used `ARCHIFY_UPDATE_CHECK_DISABLED=1`; finalize also used
`--no-update-notice`. Resource icons were downloaded as data from the official
Kubernetes community repository at pinned commit
`865c4193277becd9c826ea870f2f0dc92522abb3`; URLs and SHA-256 digests are in
`icons/manifest.json`. No remote scripts, installation, upload, or cluster
operations were performed.

Offline smoke check: Playwright opened the final HTML with all HTTP and HTTPS
requests aborted. Two SVG elements and 22 embedded PNG icons rendered, the expected title appeared, and
the attempted external request list was empty. This check targets HTML SHA-256
`6e0cd2fe0218aac60f374882d0c7c6e5e49631e25ffdb4348deb68344ae16482`.
Finalization after correcting the specification output path reproduced that
same HTML hash. The release receipts above refer to `assets/archify/kelpflux.html`;
older root-level and `resources-review-1/` receipts are historical evidence.

Automated showcase validation, deterministic delivery, strict artifact check,
and browser check passed. Browser captures passed containment, readability,
Viewer chrome and theme checks. Crossovers remain advisory: the main execution
path was visually inspected at 2048 pixels, with no node or label overlap;
secondary cross-layer edges still cross. This is not a claim of zero crossings.

Earlier `review-*`, `visual-check/`, `visual-final/`, `kelpflux-landscape.*`,
and `kelpflux.svg` files are intermediate evidence/exports, not current output.

## Resource Mapping

Local-only inventory command (no Kubernetes API access):

```sh
helm template slurm-platform chart -n slurm -f chart/values-k3s.yaml -f chart/values-2x1.yaml
```

Only YAML kind/name/namespace fields were retained in the inventory.

| Diagram role | Actual Kubernetes resource |
| --- | --- |
| Controller | StatefulSet `slurm-controller`; one Pod contains ctld/restd/sshd/munged |
| REST endpoint | Service `slurm-restapi`, selects that controller Pod |
| CPU / GPU workers | Three StatefulSets; 2x1 profile fixes one Pod per pool |
| Login / operator | Deployments `slurm-login` / `slurm-elastic-operator` |
| DRL API / snapshot / placement / reorder | Four Deployments |
| Shared storage | PVC `slurm-shared-rwx`, NFS StorageClass and provisioner Deployment |
| Controller state | PVC `slurm-ctld-state`, 1Gi RWO |
| DRA | ResourceClaimTemplates; allocation claims are not PVCs |
| Accounting (separate manifests) | Deployment `slurmdbd`, StatefulSet `mysql`, MySQL PVC |
| Metrics | Prometheus/Grafana/exporter Deployments; node-exporter DaemonSet |
| Traces | Tempo StatefulSet and OTel collector Deployment |
| Permissions | operator ServiceAccount, namespace Role and RoleBinding |
| Config / credentials | ConfigMaps; externally provisioned Secret mounts |
| Network restrictions | default-deny + named allow NetworkPolicies |

The official icon is a resource-kind badge, not the generic Kubernetes logo.
Explicit resource-kind labels remain readable at the diagram's normal size.
Dashed infrastructure links mean configuration, identity or mount relations,
not traffic forwarding. The diagram intentionally aggregates repeated
ConfigMaps/Services/policies; the inventory contains the complete merged set.

## Large Resource View

`kubernetes-resource-view.svg` is a separately authored, self-contained SVG
using the same pinned icon data and verified resource inventory. It uses
64px official icons to make StatefulSet, Pod, Service, PVC, NetworkPolicy,
ConfigMap, Secret, ServiceAccount, Role and RoleBinding distinguishable on
slides. It explicitly separates workload ownership from service selection.

The large resource view is not an Archify native output and does not claim
Archify's automated gates. Playwright rendered it to its PNG and verified
that it opened with all HTTP(S) blocked and zero external request attempts.
Its layout and key relationships were visually inspected. The interactive
native overview retains its independent passing receipts listed above.
