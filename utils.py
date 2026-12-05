import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from metrics import extract_embeddings  # Импортируем из metrics.py


def set_seed(seed=42):
    """Фиксирует все возможные генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    print(f"[utils] Random seed set to {seed}")


def plot_and_visualize(history, val_epochs, model, query_ds, gallery_ds, gallery_loader, device, save_dir, current_epoch):
    model.eval()
    fig = plt.figure(figsize=(18, 14)) 
    gs = gridspec.GridSpec(3, 6, figure=fig, hspace=0.4, wspace=0.3)

    epochs_train = np.arange(1, len(history['train_arc']) + 1)

    # Ряд 1: Лоссы
    ax1 = fig.add_subplot(gs[0, 0:3])
    ax1.plot(epochs_train, history['train_arc'], color='tab:blue')
    ax1.set_title('ArcFace Loss (train)')
    ax1.grid(True)

    ax2 = fig.add_subplot(gs[0, 3:6])
    ax2.plot(epochs_train, history['train_tri'], color='tab:orange')
    ax2.set_title('Triplet Loss (train)')
    ax2.grid(True)

    # Ряд 2: Метрики
    ax3 = fig.add_subplot(gs[1, 0:3])
    ax3.plot(val_epochs, history['val_map_excl'], marker='o', color='tab:green')
    ax3.set_title('Validation mAP (EXCL)')
    ax3.grid(True)

    ax4 = fig.add_subplot(gs[1, 3:6])
    ax4.plot(val_epochs, history['val_r1_excl'], marker='s', color='tab:red', label='Rank-1')
    ax4.plot(val_epochs, history['val_r5_excl'], marker='^', color='tab:purple', label='Rank-5')
    ax4.set_title('Validation Rank-1 & Rank-5 (EXCL)')
    ax4.legend()
    ax4.grid(True)

    # Ряд 3: Визуализация
    q_embs, q_labels, q_vids = extract_embeddings(model, DataLoader(query_ds, batch_size=128), device)
    g_embs, g_labels, g_vids = extract_embeddings(model, gallery_loader, device)

    valid_q_indices = []
    g_vids_arr = np.array(g_vids)
    g_labels_arr = np.array(g_labels)

    for i in range(len(q_labels)):
        valid_mask = (g_vids_arr != q_vids[i]) & (g_labels_arr == q_labels[i])
        if valid_mask.any():
            valid_q_indices.append(i)

    if len(valid_q_indices) > 0:
        idx = random.choice(valid_q_indices)
        q_path = query_ds.img_paths[idx]
        q_img_tensor, q_lbl, q_vid = query_ds[idx]

        q_emb = F.normalize(q_embs[idx].unsqueeze(0), dim=1).cpu()
        g_embs_norm = F.normalize(g_embs, dim=1)

        dists = 1.0 - (q_emb @ g_embs_norm.T).squeeze().numpy()

        exclude = (g_vids_arr == q_vid)
        dists[exclude] = np.inf

        best_per_video = {}
        for j in range(len(g_vids_arr)):
            if dists[j] == np.inf: continue
            vid = g_vids_arr[j]
            if vid not in best_per_video or dists[j] < best_per_video[vid][0]:
                best_per_video[vid] = (dists[j], g_labels_arr[j], j)

        candidates = list(best_per_video.values())
        candidates.sort(key=lambda x: x[0])
        topk_candidates = candidates[:5]

        ax_q = fig.add_subplot(gs[2, 0])
        ax_q.imshow(Image.open(q_path).convert('RGB'))
        ax_q.set_title(f"QUERY\nID: {q_lbl} | Vid: {q_vid}", fontsize=10)
        ax_q.axis('off')

        for i, (dist_val, g_lbl, g_idx) in enumerate(topk_candidates):
            g_path = gallery_ds.img_paths[g_idx]
            g_vid_match = g_vids[g_idx]
            is_match = (g_lbl == q_lbl)

            color = 'green' if is_match else 'red'
            title_str = f"Rank {i+1}\n{'MATCH' if is_match else 'NO'}\nVid: {g_vid_match}"

            ax = fig.add_subplot(gs[2, i+1])
            ax.imshow(Image.open(g_path).convert('RGB'))
            ax.set_title(title_str, color=color, fontweight='bold' if is_match else 'normal', fontsize=10)
            ax.axis('off')
    else:
        print("[!] Не найдено query с валидными ответами для визуализации.")

    save_path = os.path.join(save_dir, f'visual_epoch_{current_epoch}.png')
    plt.savefig(save_path, dpi=100)
    plt.show()
    plt.close()


def analyze_embeddings(model, gallery_loader, device, save_dir=None):
    """
    Извлекает эмбеддинги галереи, считает метрики кластеризации 
    и строит графики PCA и t-SNE.
    """
    print("Извлечение эмбеддингов для анализа...")
    embs, labels, _ = extract_embeddings(model, gallery_loader, device)

    # Нормализуем эмбеддинги (для косинусного расстояния)
    embs_norm = F.normalize(embs, dim=1).numpy()
    labels = np.array(labels)

    # ---- 1. Расчет метрик кластеризации ----

    print("\n--- Метрики кластеризации ---")
    sil_score = silhouette_score(embs_norm, labels, metric='cosine')
    db_score = davies_bouldin_score(embs_norm, labels)
    ch_score = calinski_harabasz_score(embs_norm, labels)

    print(f"Silhouette Score: {sil_score:.4f}")
    print(f"Davies-Bouldin Index: {db_score:.4f}")
    print(f"Calinski-Harabasz Index: {ch_score:.2f}")

    # ---- 2. Снижение размерности ----
    print("\nЗапуск PCA и t-SNE")
    pca = PCA(n_components=2, random_state=42)
    embs_pca = pca.fit_transform(embs_norm)

    tsne = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=42)
    embs_tsne = tsne.fit_transform(embs_norm)

    # ---- 3. Визуализация ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    unique_labels = np.unique(labels)
    # Берем цветовую карту, чтобы у каждого кита был свой цвет
    cmap = plt.get_cmap('tab20', len(unique_labels))

    # График PCA
    for i, lbl in enumerate(unique_labels):
        idx = (labels == lbl)
        axes[0].scatter(embs_pca[idx, 0], embs_pca[idx, 1], 
                        color=cmap(i), label=f'ID {lbl}', alpha=0.7, s=30)
    axes[0].set_title(f'PCA (2D)\nSilhouette: {sil_score:.3f}')
    axes[0].grid(True, alpha=0.3)

    # График t-SNE
    for i, lbl in enumerate(unique_labels):
        idx = (labels == lbl)
        axes[1].scatter(embs_tsne[idx, 0], embs_tsne[idx, 1], 
                        color=cmap(i), label=f'ID {lbl}', alpha=0.7, s=30)
    axes[1].set_title(f't-SNE (2D)\nDavies-Bouldin: {db_score:.3f}')
    axes[1].grid(True, alpha=0.3)

    handles, labels_legend = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc='center right', title="Whale ID", bbox_to_anchor=(1.05, 0.5))

    plt.tight_layout()

    if save_dir:
        save_path = os.path.join(save_dir, 'embedding_analysis.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"График сохранен в {save_path}")

    plt.show()
