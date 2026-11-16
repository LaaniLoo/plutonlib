#!/usr/bin/env python3

from plutonlib.pbs_job import create_run_script, submit_run_script,check_job,pbs_parser
from pathlib import Path
import argparse

def main():
    parser = argparse.ArgumentParser(parents=[pbs_parser()],formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.set_defaults(job_name=None)

    parser.add_argument("-f","--file-path",required=True,help="path to file for pbs to run")
    args = parser.parse_args()

    file_path = Path(args.file_path).expanduser().resolve()
    if args.job_name is None:
        args.job_name = file_path.stem

    if not file_path.is_file():
        parser.error(f"{file_path} does not exist")

    if file_path.suffix == ".py":
        cmd = f"python {file_path}"
    elif file_path.suffix == ".sh":
        cmd = f"bash {file_path}"
    else:
        cmd = str(file_path)

    script_info = create_run_script(
        cmd=cmd,
        job_name=args.job_name,
        job_length=args.job_length,
        nodes=args.nodes,
        cpus=args.cpus,
        memory=args.memory,
    )
    job_id, info_str = submit_run_script(script_info=script_info)

if __name__ == "__main__":
    main()