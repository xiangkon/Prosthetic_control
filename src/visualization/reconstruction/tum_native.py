"""Display-only seven-coordinate animation; no changes to reconstruction data."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from src.motion_reconstruction.tum_native.schema import SCHEMA, Q_NAMES, canonical_hash
from src.motion_decoding.velocity import native_velocity


def hand_geometry(rotations, origins, tip_local):
    """Rigid open-hand drawing in native hand coordinates (distal direction +Z)."""
    rotations, origins = np.asarray(rotations), np.asarray(origins)
    tip = np.asarray(tip_local, dtype=float)
    length = np.linalg.norm(tip)
    if tip.shape != (3,) or not np.isfinite(length) or length < 1e-6:
        raise ValueError('Invalid reference wrist-to-hand vector')
    if rotations.shape != (len(origins), 3, 3) or origins.shape != (len(origins), 3):
        raise ValueError('Expected hand rotations[N,3,3] and wrist origins[N,3]')
    z = tip / length
    transverse = np.eye(3)[np.argmin(abs(z))] if abs(z[0]) > .95 else np.array([1., 0, 0])
    x = transverse - z * np.dot(z, transverse)
    x /= np.linalg.norm(x)
    basis = np.column_stack([x, np.cross(z, x), z])
    scale = float(np.clip(length / .085, .5, 1.8))
    palm_local = np.array([[-.027, 0, .012], [.027, 0, .012], [.038, 0, .085], [-.034, 0, .085]]) * scale
    fingers_local = []
    for lateral, finger_length in [(-.028, .058), (-.009, .080), (.012, .087), (.032, .075)]:
        fingers_local.append(np.array([[lateral, 0, .080], [lateral * 1.12, 0, .080 + finger_length * .48],
            [lateral * 1.2, 0, .080 + finger_length * .78], [lateral * 1.25, 0, .080 + finger_length]]) * scale)
    fingers_local.append(np.array([[.025, 0, .028], [.052, -.005, .047], [.069, -.008, .067], [.079, -.010, .082]]) * scale)
    def world(points):
        return np.einsum('nij,kj->nki', rotations, points @ basis.T) + origins[:, None]
    palm = world(palm_local)
    fingers = np.stack([world(points) for points in fingers_local], axis=1)
    roots = fingers[:, :, 0]
    metacarpals = np.stack([np.broadcast_to(origins[:, None], roots.shape), roots], axis=2)
    return dict(palm=palm, fingers=fingers, metacarpals=metacarpals, scale=scale,
                drawing_basis_M=basis, description='Fixed open-hand schematic; finger motion is not reconstructed')


def create_view(trial_dir, frame=0):
    """Create the shared desktop/preview scene without opening a GUI window."""
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    trial_dir = Path(trial_dir).resolve()
    report = json.loads((trial_dir / 'report.json').read_text(encoding='utf-8'))
    model = json.loads((trial_dir.parents[1] / 'model.json').read_text(encoding='utf-8'))
    if report.get('schema') != SCHEMA or model.get('schema') != SCHEMA or report.get('model_hash') != canonical_hash(model):
        raise ValueError('需要模型与报告匹配的v002重建结果')
    with np.load(trial_dir / 'reconstruction.npz', allow_pickle=False) as z:
        if z['schema'].item() != SCHEMA or z['q_names'].tolist() != Q_NAMES or z['angle_unit'].item() != 'rad' or z['length_unit'].item() != 'm':
            raise ValueError('v002结果的版本、角度列或单位不正确')
        t, q, names, bones, raw, valid, segment_r, segment_p, flags = [z[k] for k in
            ['t', 'q', 'q_names', 'bones_m', 'raw_markers_m', 'relative_valid', 'segment_R', 'segment_origins_m', 'flags']]
    if not 0 <= frame < len(t):
        raise ValueError(f'--frame must be between 0 and {len(t)-1}')
    hand = hand_geometry(segment_r[:, 3], segment_p[:, 3], model['hand_tip_M_m'])
    # Use the decoder's native-clock implementation, before any EMG resampling.
    # Flags describe support quality and never remove finite derivative values.
    velocity, velocity_flags, velocity_stats = native_velocity(t, q, flags)
    fig = Figure(figsize=(18, 10))
    grid = fig.add_gridspec(7, 3, width_ratios=[1.1, 1., 1.], left=.035, right=.98,
                           top=.91, bottom=.075, hspace=.85, wspace=.32)
    ax = fig.add_subplot(grid[:, 0], projection='3d')
    line, = ax.plot([], [], [], 'o-', color='#287b65', lw=2.6, ms=4, label='Functional chain')
    scatter, = ax.plot([], [], [], '.', color='#477b9d', alpha=.5, label='Raw markers')
    palm = Poly3DCollection([], facecolors='#e1ab81', edgecolors='#985a39', alpha=.6, linewidths=1)
    ax.add_collection3d(palm, autolim=False)
    fingers = [ax.plot([], [], [], color='#985a39', lw=2, marker='o', ms=2)[0] for _ in range(5)]
    metacarpals = Line3DCollection([], colors='#985a39', linewidths=1, alpha=.8)
    ax.add_collection3d(metacarpals, autolim=False)
    axes = [ax.plot([], [], [], color=color, lw=1.6)[0] for color in ['#c74a43', '#3b9656', '#437bc7']]
    ax.text2D(.02, .96, 'Open-hand schematic; fixed fingers\nHand frame: X red / Y green / Z blue',
              transform=ax.transAxes, fontsize=8, color='#606060')
    points = np.concatenate([bones.reshape(-1, 3), hand['palm'].reshape(-1, 3), hand['fingers'].reshape(-1, 3)])
    points = points[np.isfinite(points).all(1)]
    measured = raw.reshape(-1, 3)
    measured = measured[np.isfinite(measured).all(1)]
    if len(measured):
        points = np.concatenate([points, np.quantile(measured, [.005, .995], axis=0)])
    if not len(points):
        raise ValueError('No finite geometry or markers to display')
    lower, upper = points.min(0), points.max(0)
    center = (lower + upper) / 2
    radius = max(.15, float(np.max(upper-lower) / 2 * 1.1))
    limits = [(v-radius, v+radius) for v in center]
    def reset_view(_=None):
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=22, azim=-65)
        fig.canvas.draw_idle()
    reset_view()
    ax.legend(loc='upper right', fontsize=8)
    cursors = []
    angle_axes, velocity_axes, angle_lines, velocity_lines = [], [], [], []
    colors = ['#536e9a'] * 3 + ['#287b65', '#168eac', '#b47a19', '#ad426f']
    fig.text(.51, .945, 'Joint angle (deg)', ha='center', fontsize=11)
    fig.text(.84, .945, 'Angular velocity (deg/s)', ha='center', fontsize=11)
    fig.text(.5, .015, 'Angle: gray = quality rejected. Velocity: all finite estimates; SG 51 samples / order 3; 50 ms edges excluded.',
             ha='center', fontsize=9, color='#606060')
    for k in range(7):
        axis = fig.add_subplot(grid[k, 1])
        angle_lines.append(axis.plot(t, np.rad2deg(q[:, k]), color='.7', lw=.8)[0])
        axis.plot(t, np.where(valid[:, k], np.rad2deg(q[:, k]), np.nan), color=colors[k], lw=1)
        axis.set(ylabel='deg', xlim=(t[0], t[-1]))
        axis.set_title(str(names[k]), loc='left', fontsize=9, pad=2)
        cursors.append(axis.axvline(t[frame], color='#b33c35', lw=.7))
        angle_axes.append(axis)
        vaxis = fig.add_subplot(grid[k, 2], sharex=axis)
        velocity_lines.append(vaxis.plot(t, np.rad2deg(velocity[:, k]), color=colors[k], lw=1)[0])
        vaxis.axhline(0, color='.65', linestyle='--', lw=.6)
        vaxis.set(ylabel='deg/s', xlim=(t[0], t[-1]))
        vaxis.set_title(str(names[k]), loc='left', fontsize=9, pad=2)
        cursors.append(vaxis.axvline(t[frame], color='#b33c35', lw=.7))
        velocity_axes.append(vaxis)
        for item in (axis, vaxis):
            item.tick_params(labelsize=8, labelbottom=k == 6)
            item.grid(alpha=.18)
    angle_axes[-1].set_xlabel('MoCap time (s)')
    velocity_axes[-1].set_xlabel('MoCap time (s)')
    status = fig.suptitle('', fontsize=11)
    def set_line(artist, values):
        artist.set_data_3d(values[:, 0], values[:, 1], values[:, 2])
    def update(i):
        i = int(i)
        if not 0 <= i < len(t):
            raise IndexError('Frame outside reconstruction')
        set_line(line, bones[i]); set_line(scatter, raw[i])
        pp = hand['palm'][i]
        good = np.isfinite(pp).all()
        palm.set_verts([pp] if good else [])
        metacarpals.set_segments(hand['metacarpals'][i] if good else [])
        for artist, values in zip(fingers, hand['fingers'][i]):
            set_line(artist, values)
        origin, rotation = segment_p[i, 3], segment_r[i, 3]
        for k, artist in enumerate(axes):
            set_line(artist, np.stack([origin, origin + rotation[:, k] * .05]))
        for cursor in cursors:
            cursor.set_xdata([t[i], t[i]])
        status.set_text(f'{trial_dir.parents[1].name} / {trial_dir.name}   t={t[i]:.3f}s   Frame {i+1}/{len(t)}')
        fig.canvas.draw_idle()
    update(frame)
    return fig, dict(update=update, reset_view=reset_view, hand=hand, time=t, q=q,
        velocity=velocity, velocity_flags=velocity_flags, velocity_stats=velocity_stats,
        angle_axes=angle_axes, velocity_axes=velocity_axes, angle_lines=angle_lines,
        velocity_lines=velocity_lines, cursors=cursors, markers=scatter, hand_axes=axes,
        frame=frame, trial_dir=trial_dir)


class NativeReconstructionViewer:
    """Tk desktop controls with an embedded Matplotlib scene."""
    def __init__(self, root, figure, scene, fps=30.):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.root, self.figure, self.scene = root, figure, scene
        self.time = scene['time']
        self.frame = scene['frame']
        self.playhead = float(self.time[self.frame])
        self.playing = False
        self.closed = False
        self.last_error = ''
        self.library = scene['trial_dir'].parents[2]
        self.updating_slider = True
        self.interval_ms = max(1, int(round(1000 / fps)))
        self.last_tick = perf_counter()
        root.title('TUM 新方法002：骨架、七角度与角速度')
        width, height = min(1800, root.winfo_screenwidth()-80), min(1050, root.winfo_screenheight()-100)
        root.geometry(f'{width}x{height}+40+40')
        root.minsize(min(1150,width), min(750,height))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)
        header = ttk.Frame(root, padding=(10,6))
        header.grid(row=0,column=0,sticky='ew')
        ttk.Label(header,text='新方法002 · 七角度与角速度',font=('Microsoft YaHei UI',11,'bold')).pack(side='left')
        ttk.Label(header,text='角速度：原生500 Hz · 51点三阶SG · 两端各排除50 ms').pack(side='right')
        navigation = ttk.Frame(root,padding=(10,3))
        navigation.grid(row=1,column=0,sticky='ew')
        ttk.Button(navigation,text='打开重建文件…',command=self.open_file).pack(side='left')
        ttk.Button(navigation,text='选择结果根目录…',command=self.open_library).pack(side='left',padx=5)
        self.subject, self.trial = tk.StringVar(), tk.StringVar()
        ttk.Label(navigation,text='受试者').pack(side='left',padx=(8,3))
        self.subject_box = ttk.Combobox(navigation,textvariable=self.subject,width=12,state='readonly')
        self.subject_box.pack(side='left')
        self.subject_box.bind('<<ComboboxSelected>>',self.choose_subject)
        ttk.Label(navigation,text='试验').pack(side='left',padx=(8,3))
        self.trial_box = ttk.Combobox(navigation,textvariable=self.trial,width=12,state='readonly')
        self.trial_box.pack(side='left')
        self.trial_box.bind('<<ComboboxSelected>>',self.choose_trial)
        self.previous = ttk.Button(navigation,text='上一条',command=lambda:self.step_record(-1))
        self.previous.pack(side='left',padx=(10,5))
        self.next = ttk.Button(navigation,text='下一条',command=lambda:self.step_record(1))
        self.next.pack(side='left')
        self.info = tk.StringVar()
        ttk.Label(root,textvariable=self.info,padding=(10,2),wraplength=1050).grid(row=2,column=0,sticky='ew')
        self.body = ttk.Frame(root)
        self.body.grid(row=3,column=0,sticky='nsew')
        self.canvas = FigureCanvasTkAgg(figure,master=self.body)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.toolbar_host = ttk.Frame(root)
        self.toolbar_host.grid(row=4,column=0,sticky='ew')
        self.toolbar = NavigationToolbar2Tk(self.canvas,self.toolbar_host,pack_toolbar=False)
        self.toolbar.pack(side='left',fill='x')
        controls = ttk.Frame(root,padding=(10,5))
        controls.grid(row=5,column=0,sticky='ew')
        controls.columnconfigure(3,weight=1)
        self.play_button = ttk.Button(controls,text='播放',command=self.toggle_play)
        self.play_button.grid(row=0,column=0,padx=(0,6))
        ttk.Button(controls,text='上一帧',command=lambda:self.step(-1)).grid(row=0,column=1,padx=3)
        ttk.Button(controls,text='下一帧',command=lambda:self.step(1)).grid(row=0,column=2,padx=3)
        self.slider = ttk.Scale(controls,from_=float(self.time[0]),to=float(self.time[-1]),command=self.seek)
        self.slider.set(self.playhead)
        self.slider.grid(row=0,column=3,sticky='ew',padx=10)
        self.speed = tk.StringVar(value='1')
        ttk.Label(controls,text='倍速').grid(row=0,column=4)
        ttk.Combobox(controls,textvariable=self.speed,values=('0.1','0.25','0.5','1','1.5','2'),
                     state='readonly',width=5).grid(row=0,column=5,padx=4)
        ttk.Button(controls,text='重置视角',command=lambda:self.scene['reset_view']()).grid(row=0,column=6,padx=6)
        self.markers_visible = tk.BooleanVar(value=True)
        self.axes_visible = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls,text='原始标记',variable=self.markers_visible,command=self.update_visibility).grid(row=0,column=7)
        ttk.Checkbutton(controls,text='手部坐标轴',variable=self.axes_visible,command=self.update_visibility).grid(row=0,column=8)
        self.status = tk.StringVar()
        ttk.Label(root,textvariable=self.status,padding=(10,3)).grid(row=6,column=0,sticky='w')
        root.bind('<space>',lambda event:self.toggle_play())
        root.bind('<Left>',lambda event:self.step(-1))
        root.bind('<Right>',lambda event:self.step(1))
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.updating_slider = False
        self.sync_navigation()
        self.show_frame(self.frame)
        self.canvas.draw()
        self.after_id = root.after(self.interval_ms,self.tick)

    @staticmethod
    def result_paths(directory):
        """List complete saved records in one native reconstruction root."""
        directory = Path(directory)
        return sorted(p.parent.resolve() for p in directory.glob('subj_*/trials/trial_*/reconstruction.npz')
                      if (p.parent/'report.json').is_file() and (p.parent.parents[1]/'model.json').is_file())

    def sync_navigation(self):
        current = self.scene['trial_dir']
        self.paths = self.result_paths(self.library)
        if current not in self.paths:
            self.paths = sorted([*self.paths,current])
        self.subject.set(current.parents[1].name)
        self.trial.set(current.name)
        self.subject_box.configure(values=sorted({p.parents[1].name for p in self.paths}))
        self.trial_box.configure(values=[p.name for p in self.paths if p.parents[1].name==self.subject.get()])
        index = self.paths.index(current)
        self.previous.configure(state='normal' if index>0 else 'disabled')
        self.next.configure(state='normal' if index<len(self.paths)-1 else 'disabled')
        self.info.set(f'{current / "reconstruction.npz"}    记录 {index+1}/{len(self.paths)}')

    @staticmethod
    def dispose_canvas(canvas):
        widget = canvas.get_tk_widget()
        canvas.toolbar = None
        # Cancel callbacks on the widget that registered them, before replacing it.
        for name in ('_idle_draw_id','_event_loop_id'):
            callback = getattr(canvas,name,None)
            if callback is not None:
                widget.after_cancel(callback)
                setattr(canvas,name,None)
        widget.destroy()

    def load(self, path, show_error=True, library=None):
        """Validate and render a candidate before replacing the current scene."""
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        figure = canvas = toolbar = None
        try:
            path = Path(path).resolve()
            if path.is_file():
                if path.name!='reconstruction.npz':
                    raise ValueError('请选择新方法的 reconstruction.npz 文件')
                path = path.parent
            figure, scene = create_view(path)
            canvas = FigureCanvasTkAgg(figure,master=self.body)
            toolbar = NavigationToolbar2Tk(canvas,self.toolbar_host,pack_toolbar=False)
            canvas.draw()
        except Exception as error:
            if toolbar is not None: toolbar.destroy()
            if canvas is not None: self.dispose_canvas(canvas)
            if figure is not None: figure.clear()
            self.last_error = str(error)
            self.sync_navigation()
            if show_error:
                from tkinter import messagebox
                messagebox.showerror('无法加载重建结果',self.last_error,parent=self.root)
            return False
        self.playing = False
        self.play_button.configure(text='播放')
        old_figure, old_canvas, old_toolbar = self.figure, self.canvas, self.toolbar
        self.figure, self.scene, self.canvas, self.toolbar = figure, scene, canvas, toolbar
        self.time, self.frame = scene['time'], 0
        self.playhead = float(self.time[0])
        self.last_tick = perf_counter()
        self.last_error = ''
        self.library = Path(library).resolve() if library is not None else path.parents[2]
        self.updating_slider = True
        try:
            self.slider.configure(from_=float(self.time[0]),to=float(self.time[-1]))
        finally:
            self.updating_slider = False
        old_toolbar.destroy()
        self.dispose_canvas(old_canvas)
        old_figure.clear()
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.toolbar.pack(side='left',fill='x')
        self.sync_navigation()
        self.show_frame(0)
        self.update_visibility()
        return True

    def step_record(self, delta):
        index = self.paths.index(self.scene['trial_dir'])+delta
        if 0<=index<len(self.paths):
            self.load(self.paths[index])

    def choose_subject(self, event=None):
        paths = [p for p in self.paths if p.parents[1].name==self.subject.get()]
        if paths: self.load(paths[0])
        else: self.sync_navigation()

    def choose_trial(self, event=None):
        paths = [p for p in self.paths if p.parents[1].name==self.subject.get() and p.name==self.trial.get()]
        if paths: self.load(paths[0])
        else: self.sync_navigation()

    def open_file(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.root,title='选择新方法重建结果',
            initialdir=self.scene['trial_dir'],filetypes=[('新方法重建结果','reconstruction.npz'),('NPZ文件','*.npz')])
        if path: self.load(path)

    def open_library(self):
        from tkinter import filedialog, messagebox
        directory = filedialog.askdirectory(parent=self.root,title='选择含subj_*/trials/的结果根目录',initialdir=self.library)
        if directory:
            paths = self.result_paths(directory)
            if paths: self.load(paths[0],library=directory)
            else: messagebox.showinfo('无匹配数据','此目录下没有完整的新方法试验结果。',parent=self.root)

    def show_frame(self, frame):
        self.frame = int(np.clip(frame,0,len(self.time)-1))
        self.scene['update'](self.frame)
        self.updating_slider = True
        try:
            self.slider.set(float(self.time[self.frame]))
        finally:
            self.updating_slider = False
        self.status.set(f'{self.scene["trial_dir"].parents[1].name} / {self.scene["trial_dir"].name}'
                        f'    时间 {self.time[self.frame]:.3f} s    帧 {self.frame+1}/{len(self.time)}'
                        '    角速度单位 °/s；端点、短片段和缺口处无有效求导值')

    def seek(self, value):
        if self.updating_slider:
            return
        self.playhead = float(value)
        self.last_tick = perf_counter()
        self.show_frame(min(int(np.searchsorted(self.time,self.playhead)),len(self.time)-1))

    def toggle_play(self):
        self.playing = not self.playing
        self.play_button.configure(text='暂停' if self.playing else '播放')
        self.last_tick = perf_counter()

    def step(self, delta):
        if self.playing:
            self.toggle_play()
        self.show_frame(self.frame+delta)
        self.playhead = float(self.time[self.frame])

    def update_visibility(self):
        self.scene['markers'].set_visible(self.markers_visible.get())
        for artist in self.scene['hand_axes']:
            artist.set_visible(self.axes_visible.get())
        self.canvas.draw_idle()

    def tick(self):
        if self.closed:
            return
        now = perf_counter()
        if self.playing:
            value = self.playhead+(now-self.last_tick)*float(self.speed.get())
            span = self.time[-1]-self.time[0]
            self.playhead = float(self.time[0]+(value-self.time[0])%span) if value>self.time[-1] else value
            frame = min(int(np.searchsorted(self.time,self.playhead)),len(self.time)-1)
            if frame != self.frame:
                self.show_frame(frame)
        self.last_tick = now
        self.after_id = self.root.after(self.interval_ms,self.tick)

    def close(self):
        self.closed = True
        self.playing = False
        self.root.after_cancel(self.after_id)
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description='Tk viewer: native skeleton, seven angles and SG angular velocities')
    p.add_argument('trial_dir', type=Path)
    p.add_argument('--save', type=Path, help='Save a static diagnostic image')
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--frame', type=int, default=0, help='Initial/source-array frame index, starting at zero')
    a = p.parse_args()
    if not np.isfinite(a.fps) or a.fps <= 0:
        p.error('--fps must be positive and finite')
    fig, scene = create_view(a.trial_dir, frame=a.frame)
    if a.save:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig)
        a.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.save, dpi=140)
    else:
        import tkinter as tk
        from .legacy_g99 import enable_dpi_awareness
        enable_dpi_awareness()
        root = tk.Tk()
        NativeReconstructionViewer(root,fig,scene,fps=a.fps)
        root.mainloop()
