import argparse, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import (load_chain, time_to_expiry, parity_forward_df, apply_data_driven_filters,
                   fit_w_of_k, build_density, bucket_table, FilterInfo)

def save_plots(outdir, df_raw, filt_info, df_best, w_of_k, K_dense, fK, buckets):
    os.makedirs(outdir, exist_ok=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    df_raw.loc[(df_raw['spr_frac'].notna())&(df_raw['spr_frac']<1.0),'spr_frac'].hist(bins=40, ax=ax)
    ax.axvline(filt_info.spread_cut, linestyle='--')
    ax.set_title('Relative spread distribution & cutoff'); ax.set_xlabel('(ask - bid)/mid'); ax.set_ylabel('Count')
    fig.tight_layout(); fig.savefig(os.path.join(outdir,'spread_hist.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots()
    ax.scatter(df_best['k'], df_best['w'], s=8, alpha=0.6, label='Kept quotes')
    import numpy as np
    ks = np.linspace(-filt_info.k_max, filt_info.k_max, 400)
    ax.plot(ks, w_of_k(ks), lw=1.5, label='Smile fit')
    ax.set_title('Total variance smile'); ax.set_xlabel('k = ln(K/F)'); ax.set_ylabel('w(k) = σ² T')
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir,'smile.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(K_dense, fK, lw=1.5, label='PDF')
    ax.set_title('Terminal PDF'); ax.set_xlabel('Terminal level'); ax.set_ylabel('Density')
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir,'pdf.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots()
    ax.bar(buckets['Bracket'], buckets['Probability'])
    ax.set_title('Bucket probabilities'); ax.set_xticklabels(buckets['Bracket'], rotation=45, ha='right')
    ax.set_ylabel('Probability'); fig.tight_layout(); fig.savefig(os.path.join(outdir,'buckets.png'), dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description='Options-implied terminal density (RN) from an options chain CSV.')
    ap.add_argument('--csv', required=True); ap.add_argument('--snapshot', required=True); ap.add_argument('--expiry', required=True)
    ap.add_argument('--bucket-width', type=int, default=200); ap.add_argument('--outdir', default='artifacts'); ap.add_argument('--save-plots', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df_raw = load_chain(args.csv); T = time_to_expiry(args.snapshot, args.expiry)
    pr = parity_forward_df(df_raw, T)
    df_best, filt_info = apply_data_driven_filters(df_raw, pr.F, T)
    w_of_k, used = fit_w_of_k(df_best)
    K_dense, fK, s_opt, neg_pen = build_density(pr.F, pr.DF, pr.r, T, w_of_k, filt_info.k_max)
    buckets = bucket_table(pr.F, K_dense, fK, width=args.bucket_width)
    diag = pd.DataFrame({'F':[pr.F],'DF':[pr.DF],'r':[pr.r],'T':[T],'spread_cutoff':[filt_info.spread_cut],
                         'delta_band':[filt_info.delta_band],'k_max':[filt_info.k_max],'quotes_used':[filt_info.used],
                         'smile_model':[used],'call_smoothing_opt':[s_opt],'neg_area_penalty':[neg_pen],
                         'pdf_mass_check':[float(np.trapz(fK, K_dense))]})
    buckets.to_csv(os.path.join(args.outdir,'buckets.csv'), index=False)
    diag.to_csv(os.path.join(args.outdir,'diagnostics.csv'), index=False)
    if args.save_plots: save_plots(args.outdir, df_raw, filt_info, df_best, w_of_k, K_dense, fK, buckets)
    print('Artifacts saved to', args.outdir)
