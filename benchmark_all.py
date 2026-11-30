import os
import subprocess
import glob
import sys


def run():
    print("=================================================================")
    print(" BẮT ĐẦU CHẠY KIỂM THỬ TOÀN BỘ TEST CASES & SO SÁNH GA vs DPSO ")
    print("=================================================================\n")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(current_dir, "vrptw_solver.py")
    test_files = sorted(glob.glob(os.path.join(current_dir, "testcases", "vrptw_*.txt")))

    for tf in test_files:
        rel_tf = os.path.relpath(tf, current_dir)
        print(f">>> Running: python vrptw_solver.py {rel_tf}")
        cmd = [sys.executable, script_path, tf, "--plot"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print(res.stdout)
        if res.stderr:
            print("Lỗi/Cảnh báo:", res.stderr)
        print("-" * 65)


if __name__ == "__main__":
    run()
