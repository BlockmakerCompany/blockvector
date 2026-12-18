# BlockVector Helm chart

Deploys BlockVector v2.0.0 (`/v1` REST plane) with optional add-ons:

- **Concrete sidecar** (`concrete.enabled`): shares a memory-backed
  `/dev/shm` emptyDir with the engine, providing the `"BVM2"` telemetry slot
  and/or the `"BVC2"` zero-copy data plane (`concrete.dataPlane.enabled`).
- **La Roca PubSub** (`pubsub.enabled`): a separate Deployment + Service used
  as the RED telemetry broker; BlockVector is pointed at it automatically.

## Install

```bash
# Minimal: one BlockVector pod with a 5Gi dataset PVC
helm install bv ./charts/blockvector

# With Concrete (BVM2 telemetry + BVC2 SHM data plane)
helm install bv ./charts/blockvector \
  --set concrete.enabled=true \
  --set concrete.dataPlane.enabled=true \
  --set telemetry.mode=concrete

# With the PubSub broker add-on (RED telemetry over HTTP)
helm install bv ./charts/blockvector \
  --set pubsub.enabled=true \
  --set telemetry.mode=pubsub

# Sharded: one release per shard, each with its own dataset/WAL
helm install bv0 ./charts/blockvector --set shards.count=3 --set shards.id=0
helm install bv1 ./charts/blockvector --set shards.count=3 --set shards.id=1
helm install bv2 ./charts/blockvector --set shards.count=3 --set shards.id=2
```

```bash
kubectl port-forward svc/bv-blockvector 8080:8080
curl http://localhost:8080/v1/health/live
```

## Key values

| Value | Default | Notes |
|-------|---------|-------|
| `image.repository` / `tag` | `blockmaker/blockvector` / `v2.0.0` | engine image |
| `config.httpPort` | `8080` | `BLOCKVECTOR_PORT` |
| `config.dimensions` | `1536` | multiple of 32 |
| `config.maxVectors` | `100000` | `0` = read-only snapshot |
| `config.walSyncMode` | `always` | `always` / `periodic` / `none` |
| `config.extraEnv` | `[]` | any other `BLOCKVECTOR_*` |
| `shards.count` / `shards.id` | `1` / `0` | shared-nothing topology |
| `telemetry.mode` | `none` | `none` / `pubsub` / `concrete` |
| `telemetry.pubsubAddress` | `""` | overrides the auto-derived broker |
| `concrete.enabled` | `false` | Concrete sidecar + `/dev/shm` |
| `concrete.dataPlane.enabled` | `false` | Story 7.2/7.3 `"BVC2"` |
| `concrete.allowGridBlocks` | `false` | allow blocks 48..63 |
| `concrete.telemetryBlock` | `1` | `"BVM2"` slot |
| `concrete.dataPlane.*` | `2 / 3 / 24 / 27 / 3` | command / payload / response blocks |
| `pubsub.enabled` | `false` | PubSub add-on Deployment + Service |
| `persistence.enabled` | `true` | PVC for dataset + WAL |
| `persistence.existingClaim` | `""` | reuse a pre-populated dataset |

The SHM block map is validated by the engine at boot: overlapping ranges or
values beyond block 47 (63 with `concrete.allowGridBlocks`) abort with exit
code 5. Plan the geometry before enabling the data plane - see
[`CONCRETE_INTEGRATION.md`](../../CONCRETE_INTEGRATION.md).
