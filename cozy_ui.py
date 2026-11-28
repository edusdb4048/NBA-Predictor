"""Rounded Tk widgets, with no external dependencies."""
import tkinter as tk
import math

BG = '#130E20'
PANEL = '#1E1730'
HOVER = '#281F40'
BORDER = '#362B54'
TEXT = '#F8FAFC'
MUTED = '#B4A7D6'
ACCENT = '#B794F4'
MINT = '#6EE7B7'
CORAL = '#FDA4AF'


def rounded(c, x1, y1, x2, y2, radius=16, **kw):
    r = min(radius, (x2-x1)/2, (y2-y1)/2)
    points = []
    for cx, cy, start in ((x2-r,y1+r,-90),(x2-r,y2-r,0),(x1+r,y2-r,90),(x1+r,y1+r,180)):
        for step in range(13):
            angle = math.radians(start+step*7.5)
            points.extend((cx+r*math.cos(angle), cy+r*math.sin(angle)))
    return c.create_polygon(*points, **kw)


class Surface(tk.Canvas):
    def __init__(self, parent, height=100, fill=PANEL, radius=16, **kw):
        super().__init__(parent, bg=BG, height=height, highlightthickness=0, **kw)
        self.fill, self.radius = fill, radius
        self.body = tk.Frame(self, bg=fill)
        self.window = self.create_window(1, 1, anchor='nw', window=self.body)
        self.bind('<Configure>', self.layout)

    def layout(self, event):
        self.delete('surface')
        rounded(self, 1, 1, event.width-1, event.height-1, self.radius,
                fill=self.fill, outline=BORDER, tags='surface')
        self.tag_lower('surface')
        self.coords(self.window, 15, 10)
        self.itemconfigure(self.window, width=max(1,event.width-30), height=max(1,event.height-20))


class Button(tk.Canvas):
    def __init__(self, parent, text, command, width=190, secondary=False):
        super().__init__(parent, width=width, height=40, bg=BG, highlightthickness=0, cursor='hand2')
        self.label, self.command, self.state, self.hover = text, command, 'normal', False
        self.secondary = secondary
        self.bind('<Configure>', lambda e: self.draw())
        self.bind('<Enter>', lambda e: self.enter(True))
        self.bind('<Leave>', lambda e: self.enter(False))
        self.bind('<Button-1>', lambda e: self.command() if self.state != 'disabled' else None)
        self.configure(takefocus=True)
        self.bind('<Return>', lambda e: self.command() if self.state != 'disabled' else None)

    def enter(self, value):
        self.hover = value
        self.draw()

    def configure(self, cnf=None, **kw):
        if 'text' in kw: self.label = kw.pop('text')
        if 'state' in kw: self.state = kw.pop('state')
        result = super().configure(cnf, **kw)
        if hasattr(self, 'label'): self.draw()
        return result

    def draw(self):
        self.delete('all')
        rounded(self, 1,1,max(self.winfo_width(),190)-1,39,12,
                fill=HOVER if self.state == 'disabled' or (self.secondary and self.hover) else PANEL if self.secondary else '#9F7AEA' if self.hover else '#8B5CF6', outline=BORDER if self.secondary else '#A78BFA')
        self.create_text(max(self.winfo_width(),190)/2,20,text=self.label,fill=TEXT,font=('Segoe UI',10,'bold'))


class Toggle(tk.Canvas):
    def __init__(self, parent, variable, command):
        super().__init__(parent,width=180,height=38,bg=BG,highlightthickness=0,cursor='hand2',takefocus=True)
        self.variable, self.command = variable, command
        self.bind('<Button-1>', self.toggle)
        self.bind('<space>', self.toggle)
        self.draw()

    def toggle(self, event=None):
        self.variable.set(not self.variable.get())
        self.draw()
        self.command()

    def draw(self):
        self.delete('all')
        active = self.variable.get()
        rounded(self,1,8,43,30,20,fill='#A78BFA' if active else BORDER,outline='')
        x = 31 if active else 13
        self.create_oval(x-8,11,x+8,27,fill=TEXT,outline='')
        self.create_text(53,19,anchor='w',text='Solo EV positivo',fill=MUTED,font=('Segoe UI',10))


class Badge(tk.Canvas):
    def __init__(self, parent, color=ACCENT, fill=HOVER):
        super().__init__(parent, height=36, bg=PANEL, highlightthickness=0)
        self.color, self.fill = color, fill

    def configure(self, cnf=None, **kw):
        label = kw.pop('text', None)
        result = super().configure(cnf, **kw)
        if label is not None:
            self.delete('all')
            text = self.create_text(14,18,anchor='w',text=label,fill=self.color,font=('Segoe UI',10,'bold'))
            width = self.bbox(text)[2]+14
            super().configure(width=width)
            shape = rounded(self,1,1,width-1,35,20,fill=self.fill,outline='')
            self.tag_lower(shape)
        return result


class DataTable(tk.Canvas):
    headings = ['Inicio', 'Partido', 'Selección', 'Casa', 'Moneyline', 'Modelo', 'Sin vig', 'Ventaja (pp)', 'EV / $100']
    weights = [1.3,1.1,.85,1.15,.85,.85,.85,1.05,1.05]

    def __init__(self, parent, sort):
        super().__init__(parent,bg=BG,highlightthickness=0,takefocus=True)
        self.rows, self.offset, self.hover, self.sort = [], 0, -1, sort
        self.bind('<Configure>',lambda e:self.draw())
        self.bind('<Motion>',self.motion)
        self.bind('<Leave>',lambda e:self.set_hover(-1))
        self.bind('<MouseWheel>',self.wheel)
        self.bind('<Button-1>',self.click)
        self.bind('<B1-Motion>',self.drag)
        self.bind('<Down>',lambda e:self.scroll(1))
        self.bind('<Up>',lambda e:self.scroll(-1))
        self.bind('<Next>',lambda e:self.scroll(self.capacity()))
        self.bind('<Prior>',lambda e:self.scroll(-self.capacity()))

    def set_rows(self, rows):
        self.rows, self.offset, self.hover = rows, 0, -1
        self.draw()

    def capacity(self): return max(1,(self.winfo_height()-52)//46)

    def scroll(self, delta):
        self.offset = max(0,min(max(0,len(self.rows)-self.capacity()),self.offset+delta))
        self.draw()

    def wheel(self,event): self.scroll(-int(event.delta/120))

    def set_hover(self,index):
        if self.hover != index:
            self.hover = index
            self.draw()

    def motion(self,event):
        self.set_hover((event.y-48)//46 if 48 <= event.y < 48+self.capacity()*46 else -1)

    def click(self,event):
        self.focus_set()
        if event.x > self.winfo_width()-20: self.drag(event)
        elif event.y < 48:
            for i,(left,right) in enumerate(self.bounds):
                if left <= event.x < right:
                    self.sort(('date','game','pick','book','odds','prob','market','edge','ev')[i])

    def drag(self,event):
        if event.x >= self.winfo_width()-24:
            total = max(0,len(self.rows)-self.capacity())
            self.offset = round(max(0,min(1,(event.y-55)/max(1,self.winfo_height()-70)))*total)
            self.draw()

    def draw(self):
        self.delete('all')
        w,h = self.winfo_width(),self.winfo_height()
        if w < 10: return
        rounded(self,1,1,w-1,h-1,16,fill=PANEL,outline=BORDER)
        rounded(self,2,2,w-2,48,16,fill='#261E3D',outline='')
        self.create_rectangle(2,27,w-2,48,fill='#261E3D',outline='')
        available = w-36
        self.bounds, x = [], 16
        for weight in self.weights:
            right = x+available*weight/sum(self.weights)
            self.bounds.append((x,right))
            x = right
        for i,((left,right),label) in enumerate(zip(self.bounds,self.headings)):
            self.create_text(right-10 if i>=4 else left+2,25,anchor='e' if i>=4 else 'w',text=label,fill=MUTED,font=('Segoe UI',9,'bold'))
        visible = self.rows[self.offset:self.offset+self.capacity()]
        for index,row in enumerate(visible):
            top = 48+index*46
            if index == self.hover: self.create_rectangle(2,top,w-15,top+46,fill=HOVER,outline='')
            self.create_line(16,top+46,w-22,top+46,fill='#292042')
            for i,((left,right),value) in enumerate(zip(self.bounds,row)):
                color = TEXT if i>=4 else '#FFFFFF' if i==2 else '#E2E8F0' if i==1 else MUTED
                if i in (7,8): color = CORAL if '-' in value else MINT
                font = ('Consolas',10) if i>=4 else ('Segoe UI',10,'bold') if i==2 else ('Segoe UI',10)
                # Clip long bookmaker names inside their column.
                limit = max(4,int((right-left-14)/7))
                value = value if len(value)<=limit else value[:limit-1]+'…'
                self.create_text(right-10 if i>=4 else left+2,top+23,anchor='e' if i>=4 else 'w',text=value,fill=color,font=font)
        if not self.rows:
            self.create_text(w/2,85,text='No hay selecciones para estos filtros.',fill=MUTED,font=('Segoe UI',11))
        if len(self.rows)>self.capacity():
            track = h-64
            size = max(28,track*self.capacity()/len(self.rows))
            y = 54+(track-size)*self.offset/max(1,len(self.rows)-self.capacity())
            rounded(self,w-12,54,w-5,h-10,4,fill=PANEL,outline='')
            rounded(self,w-12,y,w-5,y+size,4,fill='#3D315E',outline='')
