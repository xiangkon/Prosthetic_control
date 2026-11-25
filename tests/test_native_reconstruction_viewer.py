"""Native viewer integration: decoder derivatives, read-only plots and Tk controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import shutil

import numpy as np
from src.motion_reconstruction.tum_native.schema import SCHEMA, Q_NAMES, canonical_hash, sha256
from src.visualization.reconstruction.tum_native import create_view, NativeReconstructionViewer


class NativeViewerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        subject = Path(self.temp.name)/'subj_001'
        self.trial = subject/'trials'/'trial_001'
        self.trial.mkdir(parents=True)
        model = dict(schema=SCHEMA, hand_tip_M_m=[0,0,.085])
        (subject/'model.json').write_text(json.dumps(model),encoding='utf-8')
        (self.trial/'report.json').write_text(json.dumps(dict(schema=SCHEMA,model_hash=canonical_hash(model))),encoding='utf-8')
        t = np.arange(301)/500
        slopes = np.arange(1,8)/10
        q = t[:,None]*slopes
        q[140:160,1] = np.nan
        t[220:] += .1
        # Polynomial remains linear with respect to the true, discontinuous clock.
        q[220:] = t[220:,None]*slopes
        bones = np.broadcast_to(np.array([[0,0,0],[0,0,.3],[.1,0,.4],[.2,0,.2]]),(len(t),4,3)).copy()
        np.savez(self.trial/'reconstruction.npz',schema=SCHEMA,q_names=Q_NAMES,
            angle_unit='rad',length_unit='m',t=t,q=q,bones_m=bones,raw_markers_m=bones,
            relative_valid=np.zeros(q.shape,bool),flags=np.full(q.shape,8,np.uint16),
            segment_R=np.broadcast_to(np.eye(3),(len(t),4,3,3)),segment_origins_m=bones)
        self.hashes = {p:sha256(p) for p in self.trial.rglob('*') if p.is_file()}
        self.slopes=slopes

    def test_velocity_columns_use_finite_native_labels_and_shared_cursor(self):
        fig, scene=create_view(self.trial,frame=30)
        self.addCleanup(fig.clear)
        self.assertEqual(len(fig.axes),15)
        self.assertEqual(len(scene['angle_axes']),7)
        self.assertEqual(len(scene['velocity_axes']),7)
        np.testing.assert_allclose(scene['velocity'][30],self.slopes,atol=1e-10)
        self.assertTrue(np.isnan(scene['velocity'][:25]).all())
        self.assertTrue(np.isnan(scene['velocity'][-25:]).all())
        self.assertTrue(np.isnan(scene['velocity'][115:185,1]).all())
        self.assertTrue(np.isnan(scene['velocity'][195:245]).all())
        np.testing.assert_allclose(scene['velocity_lines'][0].get_ydata()[30],np.rad2deg(.1),atol=1e-10)
        self.assertEqual(scene['velocity_flags'][30,0],8)
        self.assertTrue(np.isfinite(scene['angle_lines'][0].get_ydata()).all())
        scene['update'](70)
        for cursor in scene['cursors']:
            np.testing.assert_allclose(cursor.get_xdata(),[.14,.14])
        self.assertEqual(self.hashes,{p:sha256(p) for p in self.hashes})

    def test_tk_play_seek_visibility_and_close(self):
        import tkinter as tk
        root=tk.Tk()
        root.withdraw()
        def cleanup():
            try:
                if root.winfo_exists(): root.destroy()
            except tk.TclError:
                pass
        self.addCleanup(cleanup)
        fig,scene=create_view(self.trial)
        viewer=NativeReconstructionViewer(root,fig,scene)
        self.assertEqual(viewer.canvas.get_tk_widget().winfo_class(),'Canvas')
        viewer.seek(.2)
        self.assertEqual(viewer.frame,100)
        viewer.step(1)
        self.assertEqual(viewer.frame,101)
        viewer.toggle_play()
        self.assertTrue(viewer.playing)
        root.after_cancel(viewer.after_id)
        viewer.last_tick-=.01
        viewer.tick()
        self.assertGreater(viewer.frame,101)
        viewer.step(-1)
        self.assertFalse(viewer.playing)
        viewer.markers_visible.set(False)
        viewer.axes_visible.set(False)
        viewer.update_visibility()
        self.assertFalse(scene['markers'].get_visible())
        self.assertTrue(all(not a.get_visible() for a in scene['hand_axes']))
        viewer.close()
        self.assertTrue(viewer.closed)
        self.assertEqual(self.hashes,{p:sha256(p) for p in self.hashes})

    def test_record_navigation_file_picker_and_failed_load_preserve_current(self):
        import tkinter as tk
        root=tk.Tk()
        root.withdraw()
        def cleanup():
            try:
                if root.winfo_exists(): root.destroy()
            except tk.TclError:
                pass
        self.addCleanup(cleanup)
        second=self.trial.with_name('trial_002')
        shutil.copytree(self.trial,second)
        other=Path(self.temp.name)/'subj_002'/'trials'/'trial_001'
        shutil.copytree(self.trial,other)
        shutil.copy2(self.trial.parents[1]/'model.json',other.parents[1]/'model.json')
        before={p:sha256(p) for p in Path(self.temp.name).rglob('*') if p.is_file()}
        fig,scene=create_view(self.trial)
        viewer=NativeReconstructionViewer(root,fig,scene)
        self.assertEqual(len(viewer.paths),3)
        self.assertTrue(viewer.previous.instate(['disabled']))
        viewer.seek(.2)
        viewer.toggle_play()
        viewer.step_record(1)
        self.assertEqual(viewer.scene['trial_dir'],second.resolve())
        self.assertEqual(viewer.frame,0)
        self.assertFalse(viewer.playing)
        self.assertEqual(len(viewer.scene['cursors']),14)
        viewer.step_record(-1)
        self.assertEqual(viewer.scene['trial_dir'],self.trial.resolve())
        viewer.subject.set('subj_002')
        viewer.choose_subject()
        self.assertEqual(viewer.scene['trial_dir'],other.resolve())
        self.assertTrue(viewer.next.instate(['disabled']))
        with patch('tkinter.filedialog.askopenfilename',return_value=str(second/'reconstruction.npz')):
            viewer.open_file()
        self.assertEqual(viewer.scene['trial_dir'],second.resolve())
        viewer.trial.set('trial_001')
        viewer.choose_trial()
        self.assertEqual(viewer.scene['trial_dir'],self.trial.resolve())
        viewer.seek(.2)
        viewer.toggle_play()
        current_figure,current_scene=viewer.figure,viewer.scene
        self.assertFalse(viewer.load(self.trial/'missing',show_error=False))
        self.assertIs(viewer.figure,current_figure)
        self.assertIs(viewer.scene,current_scene)
        self.assertEqual(viewer.frame,100)
        self.assertTrue(viewer.playing)
        self.assertTrue(viewer.last_error)
        with patch('tkinter.filedialog.askdirectory',return_value=self.temp.name):
            viewer.open_library()
        self.assertFalse(viewer.last_error)
        self.assertFalse(viewer.playing)
        self.assertEqual(viewer.frame,0)
        viewer.markers_visible.set(False)
        viewer.update_visibility()
        viewer.step_record(1)
        self.assertFalse(viewer.scene['markers'].get_visible())
        # Drain idle draws before closing, checking for stale old-canvas callbacks.
        root.update_idletasks()
        viewer.close()
        self.assertEqual(before,{p:sha256(p) for p in before})


if __name__=='__main__': unittest.main()
