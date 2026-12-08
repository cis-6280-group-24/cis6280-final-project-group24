"""One entry point. Help does not load models or initialize a simulator."""
import argparse,importlib,sys
COMMANDS={
"prediction-quality":("studies.prediction_quality","SIMULATION: collect/evaluate baseline candidates"),
"window-sensitivity":("studies.extended","SIMULATION: nested task windows; --report-only reads results"),
"state-timing":("studies.state_timing","scan/collect: SIMULATION; audit: INFERENCE"),
"timing-report":("studies.timing_report","OFFLINE: summarize existing early/release results"),
"trajectory-scoring":("studies.trajectory_analysis","OFFLINE by default; explicit --recover-predictions enables INFERENCE"),
"failure-timeline":("studies.failure_analysis","OFFLINE: compare saved failure and retaining trajectories"),
"paired-continuation":("studies.paired_continuation","SIMULATION: one existing endpoint, two controllers"),
"paired-report":("studies.paired_report","OFFLINE: report an existing paired continuation"),
"artifacts":("artifacts","DATA ONLY: export, verify or import a checksum-protected bundle"),
}
def main():
    args=sys.argv[1:]
    if args and args[0] in ("collect","evaluate","run","report"):
        from .studies.prediction_quality import main as legacy
        return legacy(args)
    if not args or args[0] in ("-h","--help"):
        print("Usage: python -m "+__package__+" COMMAND [options]\n")
        for name,(_,desc) in COMMANDS.items():print(f"  {name:23} {desc}")
        print("\nUse COMMAND --help for inputs and outputs. No command runs from this help page.")
        return
    command=args[0]
    if command not in COMMANDS:raise SystemExit("Unknown command; use --help")
    module=importlib.import_module("."+COMMANDS[command][0],__package__)
    sys.argv=[sys.argv[0],*args[1:]]
    module.main()
if __name__=="__main__":main()
