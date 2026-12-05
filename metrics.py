import numpy as np
import torch
import torch.nn.functional as F


def compute_metrics(query_embs, query_labels, query_vids, gallery_embs, gallery_labels, gallery_vids, ranks=(1, 5, 10)):
    query_embs = F.normalize(query_embs, dim=1)
    gallery_embs = F.normalize(gallery_embs, dim=1)

    sim = (query_embs @ gallery_embs.T).cpu().numpy()
    dists = 1.0 - sim

    q_labels = np.asarray(query_labels)
    g_labels = np.asarray(gallery_labels)
    q_vids = np.asarray(query_vids)
    g_vids = np.asarray(gallery_vids)

    aps = []
    cmc = np.zeros(max(ranks))
    n_valid = 0

    for i in range(len(q_labels)):
        d = dists[i].copy()
        exclude = (g_vids == q_vids[i])
        valid_mask = ~exclude
        d[exclude] = np.inf

        best_per_video = {}
        for j in range(len(g_vids)):
            if not valid_mask[j]:
                continue
            vid = g_vids[j]
            if vid not in best_per_video or d[j] < best_per_video[vid][0]:
                best_per_video[vid] = (d[j], g_labels[j], j)

        if not best_per_video:
            continue

        candidates = list(best_per_video.values())
        candidates.sort(key=lambda x: x[0])
        sorted_labels = np.array([c[1] for c in candidates])
        matches = (sorted_labels == q_labels[i])

        if not matches.any():
            continue

        n_valid += 1
        cumsum = np.cumsum(matches)
        prec = cumsum / np.arange(1, len(cumsum) + 1)
        aps.append((prec * matches).sum() / matches.sum())

        first_match_idx = int(np.argmax(matches))
        for r in ranks:
            if first_match_idx < r:
                cmc[r - 1] += 1

    if n_valid == 0:
        return {**{'mAP': 0.0, 'valid_queries': 0}, **{f'Rank-{r}': 0.0 for r in ranks}}

    cmc /= n_valid
    return {
        'mAP': float(np.mean(aps)),
        'valid_queries': n_valid,
        **{f'Rank-{r}': float(cmc[r - 1]) for r in ranks},
    }

@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    embs, labels, vids = [], [], []
    for imgs, lbls, v in loader:
        embs.append(model(imgs.to(device)).cpu())
        labels.extend(lbls.numpy().tolist())
        vids.extend(v)
    return torch.cat(embs, 0), labels, vids

@torch.no_grad()
def evaluate(model, query_loader, gallery_loader, device):
    q_embs, q_labels, q_vids = extract_embeddings(model, query_loader, device)
    g_embs, g_labels, g_vids = extract_embeddings(model, gallery_loader, device)
    return compute_metrics(q_embs, q_labels, q_vids, g_embs, g_labels, g_vids)
