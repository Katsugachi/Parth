import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

from .schedule import WSD
from .throughput import Decoder


@dataclass(frozen=True)
class Session:
    model: Decoder
    schedule: WSD
    identity: dict
    initial: dict | None
    state: Path | None
    base: Path | None = None


def train(args, session, batches, checkpoints, driver):
    leader = checkpoints is not None
    batch_rows = args.devices * args.batch_per_device
    step = session.initial["step"] if session.initial else 0
    row = session.initial["row"] if session.initial else 0
    last_saved = step if session.initial and args.resume_from is None else -1
    start = last_checkpoint = monotonic()
    history = deque(maxlen=32)
    if leader:
        print(f"START backend={args.backend} step={step} row={row} total_rows={batches.rows} "
              f"parameters={session.model.parameters} previous_loss="
              f"{session.initial['loss'] if session.initial else 'none'}", flush=True)
    while True:
        now = monotonic()
        if leader:
            stop = (now >= args.deadline or row + batch_rows > batches.rows
                    or session.schedule.finished(row / batch_rows)
                    or (args.max_steps is not None and step >= args.max_steps))
            save = bool(history) and step != last_saved and (stop or now - last_checkpoint >= args.checkpoint_seconds)
        else:
            stop = save = False
        stop, save = driver.sync_flags(stop, save)
        if save and leader:
            path = args.scratch / ("current.pt" if args.backend == "cuda" else "current.npz")
            try:
                driver.save(path)
                checkpoints.save(args.checkpoint_run, dict(
                    session.identity, step=step, row=row, loss=sum(history) / len(history),
                    schedule=asdict(session.schedule),
                ), path)
            finally:
                path.unlink(missing_ok=True)
            last_checkpoint = monotonic()
            last_saved = step
        if stop:
            break
        lr = session.schedule.lr(row / batch_rows)
        loss = driver.step(batches.training_batch(row, batch_rows) if leader else None, lr)
        if not math.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step + 1}")
        step += 1
        row += batch_rows
        history.append(loss)
        if leader and (len(history) == 1 or step % args.log_every == 0):
            print(f"TRAIN step={step} row={row} loss={loss:.6f} "
                  f"mean_loss={sum(history)/len(history):.6f} lr={lr:.6g} "
                  f"tokens={row * session.model.length} seconds={monotonic() - start:.1f}", flush=True)
    if leader:
        print(f"STOP step={step} row={row} seconds={monotonic() - start:.1f}", flush=True)
