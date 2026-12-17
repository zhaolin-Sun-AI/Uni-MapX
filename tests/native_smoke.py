"""Optional end-to-end native tool test with the real planner on a synthetic camera."""

import argparse
from contextlib import closing
import cv2
import numpy as np
from tests.rig import rig
from uni_mapx.notebook import EpisodeSandbox
from uni_mapx.repl_agent import PlannerClient


def main(url):
    img = np.full((480, 640, 3), 150, dtype=np.uint8)
    cv2.circle(img, (320, 240), 64, (0, 0, 230), -1)
    with rig(dict.fromkeys(("cam_head", "cam_left_wrist", "cam_right_wrist"), img)) as c:
        client = PlannerClient(url, "gpt-6.3-astra", workspace_cwd=str(c.ledger.root))
        with closing(EpisodeSandbox(c)) as book, book.listening() as path, closing(client):
            client.notebook = path
            with book.decision():
                reply = client.chat(
                    "This is a tool interface test. First use skill with name get_tcp_pose, kwargs arm=left. "
                    "Then use python to save the reported jaw_mm in a variable opening from _result, and "
                    "use ctrl.show_image(ctrl.get_rgb('head')) in python. Inspect the image returned by the tool. "
                    "Independently dry run a move via ctrl.move_to('left', [-.16,-.16,.95], dry_run=True) and print the result. "
                    "Return one final fenced Python program printing a literal string with the circle color and numeric opening in mm."
                )
            print(
                "first",
                reply["text"],
                reply["tool_calls"],
                "calls",
                c.bridge.step_count,
                "steps",
                flush=True,
            )
            assert "blue" in reply["text"].lower() and "88" in reply["text"] and book.probe_count >= 2
            with book.decision():
                second = client.chat(
                    "Use python to print opening*2. Then return one fenced Python program printing the numeric result as a literal."
                )
            print(
                "second",
                second["text"],
                second["tool_calls"],
                "calls",
                c.bridge.step_count,
                "steps",
                flush=True,
            )
            assert "177" in second["text"] and second["tool_calls"] >= 1
            assert not c.bridge.actions and c.bridge.step_count == 0
            ok, text = book.execute("assert opening>88\nctrl.open_gripper('left',target_gap_mm=45)")
            print("final", ok, text, c.bridge.step_count, flush=True)
            assert ok and c.bridge.step_count > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18933")
    main(p.parse_args().url)
