import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
NAVY, RED, GREY, ORANGE, LG = '#1f4e79', '#c0392b', '#7f8c8d', '#e67e22', '#d5dbdb'
d = pd.read_parquet('inc2.parquet'); f = d[d.att.notna()].copy()
Mm = json.load(open('res2_mech.json'))
out = {}
# ---------- Fig 1
f['lb'] = pd.cut(f.city_load, [-1, 8, 12, 16, 20, 30, 300], labels=['≤8', '9–12', '13–16', '17–20', '21–30', '>30'])
g = f.groupby(['lb', 'out_of_ground'], observed=True).late6.mean().unstack() * 100
cls = f.groupby('lb', observed=True).oog_class.value_counts(normalize=True).unstack() * 100
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
x = np.arange(len(g))
ax[0].bar(x - 0.2, g[0.0], 0.4, color=NAVY, label='own ground'); ax[0].bar(x + 0.2, g[1.0], 0.4, color=RED, label='another ground')
ax[0].set_xticks(x, g.index, fontsize=7); ax[0].set_xlabel('pumps committed citywide'); ax[0].set_ylabel('first pump > 6 min (%)'); ax[0].legend(frameon=False, fontsize=7, title='first pump from', title_fontsize=7)
ax[0].set_ylim(0, 105); ax[0].set_title('(a)', loc='left', fontsize=9)
bot = np.zeros(len(cls))
for c, col, lab in [('A_all_own_committed', RED, 'all own pumps committed'), ('B_some_committed', ORANGE, 'some committed'), ('C_none_committed', GREY, 'none recorded as committed')]:
    ax[1].bar(x, cls[c], bottom=bot, color=col, label=lab); bot += cls[c].values
ax[1].set_xticks(x, cls.index, fontsize=7); ax[1].set_xlabel('pumps committed citywide'); ax[1].set_ylabel('first pump from another ground (%)'); ax[1].legend(frameon=False, fontsize=6.5, loc='upper left'); ax[1].set_ylim(0, 62); ax[1].set_title('(b)', loc='left', fontsize=9)
yrs = sorted(Mm['late_by_year']); ax[2].plot(yrs, [Mm['late_by_year'][y] * 100 for y in yrs], 'o-', color=RED, label='first pump > 6 min'); ax[2].plot(yrs, [Mm['oog_by_year'][y] * 100 for y in yrs], 's-', color=NAVY, label='from another ground')
ax[2].set_ylim(20, 42); ax[2].set_ylabel('share of first pumps (%)'); ax[2].set_xticks(yrs, [y[2:] for y in yrs]); ax[2].set_xlabel('year (20xx; 2026 to Oct)'); ax[2].legend(frameon=False, fontsize=7); ax[2].set_title('(c)', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig('fig3/fig1.png', dpi=1000); plt.close()
out['fig1'] = dict(late_by_load=g.round(1).to_dict(), cls_by_load=cls.round(1).to_dict())
# ---------- Fig 2: FE estimates
FE = Mm['FE_late6']
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
labs = ['controls only', '+ first pump from\nanother ground', '+ citywide and\nlocal load']
for j, (s, col) in enumerate([('heat', RED), ('wet', NAVY)]):
    b = [FE['M1'][s]['b'], FE['M2_oog'][s]['b'], FE['M3_oog_load'][s]['b']]; se = [FE['M1'][s]['se'], FE['M2_oog'][s]['se'], FE['M3_oog_load'][s]['se']]
    ax[0].errorbar(np.arange(3) + (j - 0.5) * 0.18, b, yerr=1.96 * np.array(se), fmt='o', color=col, capsize=3, label={'heat': 'heat hour (≥25 °C)', 'wet': 'wet hour (≥0.5 mm/h)'}[s])
ax[0].axhline(0, color='k', lw=0.6); ax[0].set_xticks(range(3), labs, fontsize=7); ax[0].set_ylabel('change in late arrival\n(percentage points)'); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title('(a) fixed-effects estimates, 95% CI', loc='left', fontsize=9)
cb = Mm['oog_class_by_stress']; xs = ['normal', 'heat', 'rain']; bot = np.zeros(3)
for c, col, lab in [('A_all_own_committed', RED, 'all own pumps committed'), ('B_some_committed', ORANGE, 'some committed'), ('C_none_committed', GREY, 'none recorded as committed')]:
    v = np.array([cb[s][c] * 100 for s in xs]); ax[1].bar(range(3), v, bottom=bot, color=col, label=lab); bot += v
for i, s in enumerate(xs): ax[1].text(i, bot[i] + 0.6, f'{bot[i]:.1f}%', ha='center', fontsize=7)
ax[1].set_xticks(range(3), ['normal hours', 'heat hours', 'wet hours']); ax[1].set_ylabel('first pump from another ground (%)'); ax[1].set_ylim(0, 55); ax[1].legend(frameon=False, fontsize=6.5, loc='upper left', ncol=1); ax[1].set_title('(b) first pump from another ground, unadjusted', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig('fig3/fig2.png', dpi=1000); plt.close()
# ---------- Fig 3: case days (local time, corrected load)
fig, axs = plt.subplots(2, 1, figsize=(7.4, 4.8))
w = pd.read_parquet('raw/weather_local.parquet')
cases = {}
for ax, (day, wv, lab) in zip(axs, [('2021-07-12', 'precipitation', 'ECMWF IFS max rain over 5 London points (mm/h)'), ('2022-07-19', 'temperature_2m', 'ECMWF IFS max temperature over 5 London points (°C)')]):
    s = d[(d.t_call >= day) & (d.t_call < pd.Timestamp(day) + pd.Timedelta(days=1))]; sa = s[s.att.notna()]
    h = s.groupby(s.t_call.dt.hour).agg(n=('IncidentNumber', 'size'), load=('city_load', 'max'))
    ha = sa.groupby(sa.t_call.dt.hour).agg(late=('late6', 'mean'), oog=('out_of_ground', 'mean'), na=('att', 'size'))
    wd = w[(w.time >= day) & (w.time < pd.Timestamp(day) + pd.Timedelta(days=1))]; ww = wd.groupby(wd.time.dt.hour)[wv].max()
    cases[day] = dict(incidents=int(len(s)), with_attendance=int(len(sa)), late6=round(float(sa.late6.mean()), 4), oog=round(float(sa.out_of_ground.mean()), 4),
                      peak_load=float(s.city_load.max()), peak_hour_incidents=int(h.n.max()), flood_calls=int(s.flood.sum()), era5_peak=float(ww.max()), sum_numcalls=float(s.NumCalls.sum()))
    ax.bar(h.index, h.n, color='#bdc3c7', label='incidents per hour'); ax.set_ylabel('incidents / h')
    a2 = ax.twinx(); ok = ha.na >= 5
    a2.plot(ha.index[ok], ha.late[ok] * 100, '-o', color=RED, ms=3, label='% first pump > 6 min'); a2.plot(ha.index[ok], ha.oog[ok] * 100, '-s', color=NAVY, ms=3, label='% from another ground')
    a2.set_ylim(0, 100); a2.set_ylabel('%'); a2.spines['top'].set_visible(False)
    a3 = ax.twinx(); a3.spines['right'].set_position(('outward', 38)); a3.plot(h.index, h.load, '--', color='k', lw=1, label='pumps committed (peak in hour)'); a3.set_ylim(0, 130); a3.set_ylabel('pumps committed'); a3.spines['top'].set_visible(False)
    ax.set_title(f'{day} — {lab}: peak {ww.max():.1f}', fontsize=8.5, loc='left')
    if day == '2021-07-12':
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); h3, l3 = a3.get_legend_handles_labels(); ax.legend(h1 + h2 + h3, l1 + l2 + l3, frameon=False, fontsize=6.5, loc='upper left', ncol=2)
axs[1].set_xlabel('hour of day (London local time); rates shown for hours with ≥5 attended incidents')
plt.tight_layout(); plt.savefig('fig3/figS1.png', dpi=1000); plt.close(); out['cases'] = cases
# ---------- Fig 4: lead time + targets
A = json.load(open('res2_model.json')); O = json.load(open('res2_model_y_oog_late.json'))['y_oog_late_h1']
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
H = [1, 3, 6]
for k, lab, col, mk in [('climatology', 'cell mean', GREY, 'x'), ('gbm_weather', 'calendar + weather', ORANGE, 's'), ('gbm_operations', 'calendar + operations', NAVY, 'o'), ('gbm_full', 'all features', RED, 'D')]:
    ax[0].plot(H, [A[f'y_any_late_h{h}'][k]['auc'] for h in H], marker=mk, color=col, label=lab)
ax[0].set_xticks(H); ax[0].set_xlabel('forecast lead (hours)'); ax[0].set_ylabel('AUC, any late first pump'); ax[0].legend(frameon=False, fontsize=6.5); ax[0].set_ylim(0.656, 0.682); ax[0].set_title('(a) any late first pump, by lead', loc='left', fontsize=9)
ks = ['climatology', 'lr4', 'cal', 'gbm_weather', 'gbm_operations', 'gbm_full']; nm = ['cell\nmean', 'LR-4', 'calendar', '+ weather', '+ opera-\ntions', 'all']; O['cal'] = {'auc': 0.6963}
cond = O['conditional_on_incident']; cond['cal'] = 0.6003; cmap = {'cal': 'cal', 'climatology': 'clim', 'lr4': 'lr4', 'gbm_weather': 'weather', 'gbm_operations': 'operations', 'gbm_full': 'full'}
xx = np.arange(6); ax[1].bar(xx - 0.2, [O[k]['auc'] for k in ks], 0.4, color=NAVY, label='all ground-hours'); ax[1].bar(xx + 0.2, [cond[cmap[k]] for k in ks], 0.4, color=LG, edgecolor='k', lw=0.3, label='ground-hours with an incident')
ax[1].set_ylim(0.5, 0.75); ax[1].set_xticks(xx, nm, fontsize=7); ax[1].set_ylabel('AUC, late first pump\nfrom another ground'); ax[1].legend(frameon=False, fontsize=6.5, loc='upper left'); ax[1].set_title('(b) coming hour, late from another ground', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig('fig3/fig3.png', dpi=1000); plt.close()
# ---------- Fig 4: policy (final replay)
S = json.load(open('res3_sim.json')); S6 = json.load(open('res3_sim6.json'))
trig = [('every', 3, 'every hour', 'every_hour'), ('weather', 5, 'heat or rain', 'weather'), ('load', 5, 'load of 20 pumps', 'load'), ('model', 5, 'model risk', 'model')]
tg = ['random', 'cell_mean', 'calendar_gbm', 'reactive', 'lr4', 'full']
M = np.array([[S[f'main_{t}_K{k}_{s}']['per1000'] for s in tg] for t, k, _, _ in trig])
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={'width_ratios': [1.15, 1]})
ax[0].imshow(M, cmap='Blues', vmin=0, vmax=M.max(), aspect='auto')
for i in range(4):
    for j in range(6): ax[0].text(j, i, f'{M[i, j]:.1f}', ha='center', va='center', fontsize=8.5, color='white' if M[i, j] > 0.6 * M.max() else 'black')
ax[0].set_xticks(range(6), ['random', 'cell\nmean', 'calen-\ndar', 'reac-\ntive', 'LR-4', 'full\nmodel'], fontsize=8); ax[0].set_yticks(range(4), [f'{l}\n({S["trigger_hours"][h]:,} h)' for _, _, l, h in trig], fontsize=8)
ax[0].set_xlabel('which grounds receive a pump'); ax[0].set_ylabel('when pumps move'); ax[0].set_title('(a) avoided per 1,000 move-hours', loc='left', fontsize=9)
rows = [('main', 'main'), ('any_distance', 'no distance limit'), ('move_30min', 'in place after 30 min'), ('own_pump_committed_only', 'own pump committed only'), ('late_calls_only_credit', 'credit late calls only'), ('second', '+ second-pump loss')]
def val(v, s): return S[f'main_every_K3_{s}']['per1000'] if v == 'main' else (S6[f'second_pump_loss_K3_{s}'][0] if v == 'second' else S[f'sens_{v}_{s}'])
y = np.arange(len(rows))
for s, col, mk, lab in [('random', GREY, 'x', 'random'), ('calendar_gbm', ORANGE, 's', 'calendar'), ('reactive', '#27ae60', '^', 'reactive'), ('full', NAVY, 'o', 'full model')]:
    ax[1].plot([val(v, s) for v, _ in rows], y, mk, color=col, label=lab, ms=6)
ax[1].axvline(0, color='k', lw=0.6); ax[1].set_yticks(y, [l for _, l in rows], fontsize=8); ax[1].invert_yaxis(); ax[1].grid(axis='y', lw=0.3); ax[1].set_xlabel('avoided per 1,000 move-hours'); ax[1].legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1, fontsize=7, loc='upper right'); ax[1].set_xlim(-6, 42); ax[1].set_ylim(len(rows) - 0.4, -0.6)
ax[1].set_title('(b) sensitivity, every hour, K = 3', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig('fig3/fig4.png', dpi=1000); plt.close()
json.dump(out, open('res3_figs.json', 'w'), indent=1, default=float); print(json.dumps(out['cases'], indent=1))
