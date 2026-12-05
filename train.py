from tqdm import tqdm


def train_one_epoch(model, loader, arcface, triplet_loss, miner, optimizer, device):
    model.train()
    total_arc = total_tri = total_n = 0

    pbar = tqdm(loader, desc='train', leave=False)
    for imgs, labels, _ in pbar:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        embeddings = model(imgs)

        hard_pairs = miner(embeddings, labels)
        loss_tri = triplet_loss(embeddings, labels, hard_pairs)
        loss_arc = arcface(embeddings, labels)
        loss = loss_arc + loss_tri

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = imgs.size(0)
        total_arc += loss_arc.item() * bs
        total_tri += loss_tri.item() * bs
        total_n += bs
        pbar.set_postfix(arc=f"{loss_arc.item():.3f}", tri=f"{loss_tri.item():.3f}")

    return total_arc / total_n, total_tri / total_n
