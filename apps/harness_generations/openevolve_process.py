"""Private entry point for the trusted OpenEvolve controller, never for executing a candidate.

0.4.1 installs process-wide signal handlers and launches a multiprocessing pool.
Neither operation is safe inside an existing Celery worker thread or daemonic child.
Only the generated bridge may execute proposals, through the runsc sandbox.
"""

import asyncio
import json
import sys
from pathlib import Path


async def main(seed, bridge, config, output, iterations, checkpoint, result):
    from openevolve import OpenEvolve
    from openevolve.config import load_config

    controller = OpenEvolve(
        initial_program_path=seed,
        evaluation_file=bridge,
        config=load_config(config),
        output_dir=output,
    )
    best = await controller.run(
        iterations=int(iterations), checkpoint_path=checkpoint or None
    )
    population = [
        {
            "id": program.id,
            "parent_id": program.parent_id,
            "source": program.code,
            "search_metrics": program.metrics,
            "iteration": program.iteration_found,
            "island": program.metadata.get("island"),
        }
        for program in controller.database.programs.values()
        if program.metrics.get("accepted") == 1.0
    ]
    Path(result).write_text(
        json.dumps(
            {
                "population": population,
                "best": best.id if best else None,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
