"""One GPU consumer. Workers only prepare independent requests and save rows."""
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, Queue
import time

def dispatch(users, worker, gpu, size):
    queue=Queue()
    def submit(msg,limit):
        f=Future()
        queue.put((msg,limit,f))
        return f.result()
    def process(batch):
        try:
            outputs=gpu.batch([(m,n) for m,n,_ in batch])
            if len(outputs)!=len(batch):
                raise RuntimeError('batch length')
        except Exception as ex:
            if len(batch)>1 and isinstance(ex,(ValueError,RuntimeError)):
                ex.__traceback__=None
                mid=len(batch)//2
                print('Retrying split batch',len(batch),type(ex).__name__,flush=True)
            else:
                for _,_,f in batch:
                    f.set_exception(ex)
                return
        else:
            for (_,_,f),output in zip(batch,outputs):
                f.set_result(output)
            return
        process(batch[:mid])
        process(batch[mid:])
    with ThreadPoolExecutor(max_workers=size) as pool:
        jobs=[pool.submit(worker,u,x,submit) for u,x in users.items()]
        pending=set(jobs)
        try:
            while pending:
                pending={j for j in pending if not j.done()}
                if not pending:
                    break
                try:
                    group=[queue.get(timeout=.05)]
                except Empty:
                    continue
                deadline=time.monotonic()+.015
                while len(group)<min(len(pending),size):
                    try:
                        group.append(queue.get(timeout=max(0,deadline-time.monotonic())))
                    except Empty:
                        break
                # Keep equal token budgets together so no sequence gets a longer budget.
                for limit in sorted({r[1] for r in group}):
                    process([r for r in group if r[1]==limit])
            for j in jobs:
                j.result()
        except BaseException:
            for j in jobs:
                j.cancel()
            while any(not j.done() for j in jobs):
                try:
                    queue.get(timeout=.05)[2].set_exception(InterruptedError())
                except Empty:
                    pass
            raise
