"""Purple desktop dashboard for the existing NBA prediction pipeline."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import math
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox

BASE = Path(__file__).resolve().parent
from cozy_ui import BG, PANEL, TEXT, MUTED, BORDER, MINT, Surface, Button, Toggle, DataTable, Badge
PURPLE = '#A78BFA'
STEPS = ['download_current_season.py', 'validate_current_season.py', 'prepare_games.py',
         'recover_games.py', 'build_features.py', 'add_elo.py', 'download_schedule.py',
         'build_upcoming_features.py', 'predict_upcoming.py', 'download_odds.py', 'calculate_ev.py']


def credit_reset_note(today):
    if today.day == 1:
        return "Reinicio mensual de créditos previsto para hoy"
    month = today.month % 12 + 1
    year = today.year + int(month == 1)
    return f"Próximo reinicio de créditos: 01/{month:02d}/{year}"


def load_options(path, now=None):
    now = now or datetime.now(timezone.utc)
    best = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            date = datetime.fromisoformat(row['game_date'].replace('Z', '+00:00'))
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            if date <= now:
                continue
            for field in ('moneyline', 'model_probability', 'implied_probability', 'edge', 'expected_value'):
                row[field] = float(row[field])
            if not all(math.isfinite(row[f]) for f in ('moneyline', 'model_probability', 'expected_value', 'edge', 'implied_probability')):
                continue
            if not 0 <= row['model_probability'] <= 1 or row['moneyline'] == 0:
                continue
            row['date'] = date
            key = (date, row['away_team'], row['home_team'], row['bet_team'])
            if key not in best or row['expected_value'] > best[key]['expected_value']:
                best[key] = row
    return list(best.values())


class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('NBA Predictor • Moneyline')
        self.geometry('1280x800')
        self.minsize(1000, 660)
        self.configure(bg=BG)
        self.events = queue.Queue()
        self.rows = []
        self.busy = False
        self.process = None
        self.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('TProgressbar', background=PURPLE, troughcolor=PANEL, borderwidth=0, lightcolor=PURPLE, darkcolor=PURPLE, bordercolor=PANEL)
        header = tk.Frame(self, bg=BG)
        header.pack(fill='x', padx=30, pady=(26, 8))
        title = tk.Frame(header, bg=BG)
        title.pack(side='left')
        for text, color in [('🏀 NBA ', TEXT), ('/ ', '#B794F4'), ('PREDICTOR', TEXT)]:
            tk.Label(title, text=text, font=('Segoe UI', 22, 'bold'), fg=color, bg=BG).pack(side='left')
        self.refresh_button = Button(header, '↻  Actualizar datos', self.refresh)
        self.refresh_button.pack(side='right')
        tk.Label(self, text='Moneyline · Probabilidades del modelo y oportunidades de valor', fg=MUTED, bg=BG, anchor='w', font=('Segoe UI', 10)).pack(fill='x', padx=32)
        cards = tk.Frame(self, bg=BG)
        cards.pack(fill='x', padx=30, pady=(20, 10))
        self.metrics = []
        for i, title in enumerate(('⚡ CRÉDITOS API RESTANTES', '📅 PARTIDOS PRÓXIMOS', '💎 SELECCIONES CON EV POSITIVO')):
            cards.columnconfigure(i, weight=1, uniform='cards')
            card = Surface(cards, height=112)
            card.grid(row=0, column=i, sticky='ew', padx=(0 if i==0 else 6, 0 if i==2 else 6))
            tk.Label(card.body, text=title, fg=MUTED, bg=PANEL, font=('Segoe UI', 9, 'bold')).pack(anchor='w', padx=5, pady=(8,0))
            value = tk.Label(card.body, text='—', fg=MINT if i==2 else '#B794F4', bg=PANEL, font=('Segoe UI', 32, 'bold'))
            value.pack(anchor='w', padx=5)
            self.metrics.append(value)
        self.credit_note = tk.Label(self, text='', fg='#8E80B3', bg=BG, anchor='w', font=('Segoe UI', 9))
        self.credit_note.pack(fill='x', padx=34)
        controls = tk.Frame(self, bg=BG)
        controls.pack(fill='x', padx=34, pady=18)
        tk.Label(controls, text='Ordenar por', bg=BG, fg=MUTED, font=('Segoe UI',10)).pack(side='left', padx=(0, 10))
        self.sort = tk.StringVar(value='Mayor valor esperado')
        self.sort_button = Button(controls, 'Mayor valor esperado  ▾', self.choose_sort, width=220, secondary=True)
        self.sort_button.pack(side='left')
        self.positive = tk.BooleanVar(value=False)
        Toggle(controls, self.positive, self.render).pack(side='left', padx=16)
        self.decimal_odds = tk.BooleanVar(value=False)
        self.odds_toggle = tk.Checkbutton(controls, text="Cuotas decimales (x)", variable=self.decimal_odds,
                                          command=self.render, bg=BG, fg=TEXT, selectcolor=PANEL,
                                          activebackground=BG, activeforeground=TEXT, font=("Segoe UI", 10))
        self.odds_toggle.pack(side="left")
        search_box = Surface(controls, height=38, radius=12, width=235)
        search_box.pack(side='right')
        tk.Label(search_box.body, text='🔍', bg=PANEL, fg=MUTED).pack(side='left')
        self.search = tk.StringVar()
        search_entry = tk.Entry(search_box.body, textvariable=self.search, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief='flat', bd=0, font=('Segoe UI',10))
        search_entry.pack(side='left', fill='both', expand=True)
        placeholder = tk.Label(search_entry, text='Buscar equipo...', bg=PANEL, fg='#8E80B3', font=('Segoe UI',10), cursor='xterm')
        placeholder.place(x=0,y=0)
        placeholder.bind('<Button-1>', lambda e: search_entry.focus_set())
        def search_changed(*args):
            placeholder.place_forget() if self.search.get() else placeholder.place(x=0,y=0)
            self.render()
        self.search.trace_add('write', search_changed)
        search_entry.bind('<FocusIn>', lambda e: search_box.itemconfigure('surface', outline='#A78BFA'))
        search_entry.bind('<FocusOut>', lambda e: search_box.itemconfigure('surface', outline=BORDER))
        highlights = Surface(self, height=62, radius=14)
        highlights.pack(fill='x', padx=34, pady=(0,16))
        self.highlights = Badge(highlights.body)
        self.highlights.pack(side='left')
        self.ev_highlight = Badge(highlights.body, color=MINT, fill='#17332D')
        self.ev_highlight.pack(side='left', padx=14)
        self.table = DataTable(self, self.sort_column)
        self.table.bind("<Double-Button-1>", self.details)
        self.table.pack(fill='both', expand=True, padx=34)
        self.status = tk.Label(self, text='', bg=BG, fg=MUTED, anchor='w', font=('Segoe UI',9))
        self.status.pack(fill='x', padx=34, pady=(12,4))
        self.progress = ttk.Progressbar(self, mode='determinate', maximum=len(STEPS))
        self.progress.pack(fill='x', padx=34, pady=4)
        tk.Label(self, text='Probabilidad = estimación del modelo. EV = retorno neto esperado por $100; no es ganancia garantizada.\nSe muestra la mejor cuota disponible por equipo y partido. Se excluyen los encuentros ya iniciados.', bg=BG, fg=MUTED, justify='left', font=('Segoe UI',9)).pack(anchor='w',padx=34,pady=(4,18))
        self.load()
        self.after(150, self.poll)

    def choose_sort(self):
        menu = tk.Menu(self, tearoff=False, bg=PANEL, fg=TEXT, activebackground='#281F40', activeforeground='#B794F4', relief='flat', bd=1, font=('Segoe UI',10))
        for label in ('Mayor valor esperado', 'Mayor probabilidad', 'Mayor ventaja'):
            menu.add_command(label=label, command=lambda value=label: self.set_sort(value))
        try:
            menu.tk_popup(self.sort_button.winfo_rootx(), self.sort_button.winfo_rooty()+40)
        finally:
            menu.grab_release()

    def set_sort(self, value):
        self.sort.set(value)
        self.sort_button.configure(text=value+'  ▾')
        self.render()


    def credits(self):
        reset = credit_reset_note(datetime.now().date())
        try:
            data = json.loads((BASE / 'data/processed/api_usage.json').read_text(encoding='utf-8'))
            self.metrics[0].configure(text=data.get('remaining', '—'))
            raw = data.get('updated_at')
            months = ('Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Sep','Oct','Nov','Dic')
            try:
                date = datetime.fromisoformat(raw.replace('Z', '+00:00')).astimezone()
                stamp = f'{date.day:02d} {months[date.month-1]}, {date:%H:%M}'
            except (ValueError, TypeError, AttributeError):
                stamp = 'Sin fecha disponible'
            self.credit_note.configure(text=f"{reset} · Última consulta: {stamp} · Usados: {data.get('used', '—')} · Costo: {data.get('last_cost', '—')}")
        except (OSError, ValueError):
            self.credit_note.configure(text=f'{reset} · Saldo pendiente de consulta.')

    def load(self):
        self.credits()
        path = BASE / 'predictions/moneyline_value.csv'
        try:
            self.rows = load_options(path)
            stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime('%d/%m/%Y %H:%M')
            self.status.configure(text=f'Datos guardados: {stamp} · Doble clic en una fila para ver bajas, cuota y diagnóstico')
        except (OSError, ValueError, KeyError) as exc:
            self.rows = []
            self.status.configure(text=f'No se pudieron leer las predicciones ({type(exc).__name__}). Actualiza los datos.')
        self.render()

    def format_odds(self, moneyline):
        odds = float(moneyline)
        if self.decimal_odds.get():
            multiplier = 1 + (odds / 100 if odds > 0 else 100 / abs(odds))
            return f"{multiplier:.2f}x"
        return f"{odds:+.0f}"

    def render(self):
        self.table.headings = list(type(self.table).headings)
        self.table.headings[4] = "Cuota (x)" if self.decimal_odds.get() else "Moneyline"
        display_rows = []
        self.visible_rows = []
        rows = [r for r in self.rows if r['date'] > datetime.now(timezone.utc)]
        games = {(r['date'], r['away_team'], r['home_team']) for r in rows}
        self.metrics[1].configure(text=str(len(games)))
        self.metrics[2].configure(text=str(sum(r['expected_value'] > 0 for r in rows)))
        if rows:
            chance = max(rows, key=lambda r: r['model_probability'])
            value = max(rows, key=lambda r: r['expected_value'])
            self.highlights.configure(text=f"🎯 Mayor probabilidad: {chance['bet_team']} · {chance['model_probability']:.1%}")
            consensus = value.get('market_consensus')
            if consensus and abs(value['model_probability'] - float(consensus)) >= .15:
                self.ev_highlight.configure(text=f"⚠ Revisar {value['bet_team']} · Modelo {value['model_probability']:.0%} / mercado {float(consensus):.0%}")
            else:
                self.ev_highlight.configure(text=f"Mayor EV estimado: {value['bet_team']} · {value['expected_value']:+.1%}")
        else:
            self.highlights.configure(text='No hay partidos próximos con cuotas y predicciones coincidentes.')
            self.ev_highlight.configure(text='🔥 Mayor EV: —')
        key = {'Mayor valor esperado': 'expected_value', 'Mayor probabilidad': 'model_probability', 'Mayor ventaja': 'edge'}[self.sort.get()]
        query = self.search.get().strip().upper()
        for r in sorted(rows, key=lambda r: r[key], reverse=True):
            if self.positive.get() and r['expected_value'] <= 0:
                continue
            if query and query not in f"{r['away_team']} {r['home_team']}".upper():
                continue
            self.visible_rows.append(r)
            flag = "⚠ " if r.get("diagnostic","ok") != "ok" else ""
            display_rows.append((r['date'].astimezone().strftime('%d/%m · %H:%M'),
                f"{r['away_team']} @ {r['home_team']}", flag+r['bet_team'], r['bookmaker'], self.format_odds(r['moneyline']),
                f"{r['model_probability']:.1%}", f"{float(r['market_consensus']):.1%}" if r.get('market_consensus') else '—', f"{r['edge'] * 100:+.1f}", f"${r['expected_value'] * 100:+.2f}"))
        self.table.set_rows(display_rows)

    def details(self,event):
        index=self.table.offset+(event.y-48)//46
        if event.y<48 or not 0<=index<len(self.visible_rows):
            return
        r=self.visible_rows[index]
        fair=r.get("market_fair_probability")
        messagebox.showinfo(f"{r['away_team']} @ {r['home_team']} · {r['bet_team']}",
            f"Modelo {r['model_probability']:.1%} · Implícita {r['implied_probability']:.1%}"+
            (f" · Sin margen {float(fair):.1%}" if fair else "")+
            f"\n{r['bookmaker']} · Cuota {self.format_odds(r['moneyline'])} · Captura {r.get('odds_as_of','—')}"+
            (f"\nCuota en la captura anterior: {self.format_odds(r['previous_moneyline'])}" if r.get("previous_moneyline") else "")+
            f"\n\n{r.get('diagnostic','Sin diagnóstico guardado')}"+
            f"\n\nDuelos con seguimiento: {r.get('matchup_games','—')} partidos"+
            f"\nReporte oficial: {r.get('report_at') or 'sin confirmar'}"+
            f"\n\n{r.get('injury_players') or 'Sin lista de disponibilidad confirmada'}"+
            (f"\n\nOpciones de rotación por minutos recientes: {r['rotation_options']}" if r.get("rotation_options") else ""))

    def sort_column(self, col):
        mapping = {'prob': 'Mayor probabilidad', 'edge': 'Mayor ventaja', 'ev': 'Mayor valor esperado'}
        if col in mapping:
            self.set_sort(mapping[col])

    def refresh(self):
        if self.busy:
            return
        self.busy = True
        self.refresh_button.configure(state='disabled', text='Actualizando…')
        self.progress['value'] = 0
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        try:
            env = __import__('os').environ.copy()
            env['PYTHONIOENCODING'] = 'utf-8'
            log_path = BASE / 'data/processed/gui_update.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('w', encoding='utf-8') as log:
                for index, script in enumerate(STEPS):
                    self.events.put(('step', (index, script)))
                    self.process = subprocess.Popen([sys.executable, str(BASE / 'scripts' / script)], cwd=BASE,
                        stdout=log, stderr=log, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    try:
                        code = self.process.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                        raise RuntimeError(f'{script} excedió el tiempo de espera.')
                    if code:
                        raise RuntimeError(f'Falló {script}. Revisa data/processed/gui_update.log para el diagnóstico.')
            self.events.put(('done', None))
        except Exception as exc:
            self.events.put(('error', str(exc)))
        finally:
            self.process = None

    def poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == 'step':
                    index, script = payload
                    self.progress['value'] = index
                    self.status.configure(text=f'Paso {index + 1}/{len(STEPS)} · {script}')
                else:
                    self.busy = False
                    self.refresh_button.configure(state='normal', text='↻  Actualizar datos')
                    self.credits()
                    if kind == 'done':
                        self.progress['value'] = len(STEPS)
                        self.load()
                    else:
                        self.status.configure(text='Actualización incompleta. La tabla conserva los datos cargados anteriormente.')
                        messagebox.showerror('No se completó la actualización', payload)
        except queue.Empty:
            pass
        self.after(150, self.poll)

    def close(self):
        if self.busy:
            messagebox.showinfo('Actualización en curso', 'Espera a que termine la actualización antes de cerrar.')
            return
        self.destroy()


if __name__ == '__main__':
    Dashboard().mainloop()
