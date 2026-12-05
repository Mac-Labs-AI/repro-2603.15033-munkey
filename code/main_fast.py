"""Run upstream main.py unchanged, with the SDPA attention patch enabled first (see fast_attn.py)."""
import runpy
import fast_attn
fast_attn.enable()
runpy.run_path("main.py", run_name="__main__")
