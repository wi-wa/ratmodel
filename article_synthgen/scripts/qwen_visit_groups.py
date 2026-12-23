"""Batch the timing of existing logical article visits without changing source budgets."""
from collections import Counter, defaultdict, deque
from hashlib import blake2s
from itertools import islice


def group_target_prefix(queue, limit, widths):
    """Only reorder IDs already inside the original finite target, within their source."""
    counts = queue.projected_counts(limit)
    counts.subtract(source for _, source in islice(queue.replay, limit))
    for source, count in counts.items():
        pending = queue.groups[source]
        by_record = defaultdict(deque)
        for _ in range(count):
            job = pending.popleft()
            by_record[queue.records[job]].append(job)
        waves = deque(by_record.items())
        ordered = deque()
        while waves:
            record, visits = waves.popleft()
            width = widths[replica_for(source,record,len(widths))]
            for _ in range(min(width, len(visits))):
                ordered.append(visits.popleft())
            if visits:
                waves.append((record,visits))
        ordered.extend(pending)
        queue.groups[source] = ordered


def replica_for(source, record, replicas):
    key = (source+'\x00'+str(record)).encode()
    return int.from_bytes(blake2s(key,digest_size=4).digest(),'big') % replicas


class VisitGroups:
    def __init__(self, store, replicas, width, read_ahead=0):
        self.widths = [width]*replicas if isinstance(width,int) else list(width)
        if replicas<1 or len(self.widths)!=replicas or any(not 1<=n<=8 for n in self.widths):
            raise ValueError('Invalid replica count or visit group size')
        self.store = store
        self.read_ahead = read_ahead
        self.width = max(self.widths)
        self.bundles = [deque() for _ in range(replicas)]
        self.open = {}
        self.by_slot = [0]*replicas
        self.counts = Counter()
        self.size = 0
        group_target_prefix(store.queue, max(0,store.target-store.saved), self.widths)

    def finish(self, source):
        record,slot,jobs = self.open.pop(source)
        self.bundles[slot].append((source,record,jobs))
        self.by_slot[slot] += len(jobs)

    def stage(self, count):
        queue = self.store.queue
        turns = []
        for _ in range(min(count,len(queue))):
            job, source = queue.popleft()
            record = queue.records[job]
            turns.append((job,queue.mask_at_pop))
            if source in self.open and self.open[source][0]!=record:
                self.finish(source)
            if source not in self.open:
                slot = replica_for(source,record,len(self.bundles))
                self.open[source] = (record,slot,[])
            _,slot,jobs = self.open[source]
            jobs.append(job)
            if len(jobs)==self.widths[slot]:
                self.finish(source)
            self.counts[source] += 1
        self.store.reserve_turns(turns)
        self.size += len(turns)

    def discard_declined(self, source, record):
        slot = replica_for(source,record,len(self.bundles))
        if source in self.open and self.open[source][0]==record:
            self.finish(source)
        keep = deque()
        for item in self.bundles[slot]:
            if item[:2]==(source,record):
                n = len(item[2])
                self.size -= n
                self.by_slot[slot] -= n
                self.counts[source] -= n
            else:
                keep.append(item)
        self.bundles[slot] = keep

    def fill(self, room, remaining):
        # Keep bounded read-ahead so a GPU with more long outputs cannot block the others.
        # Reservation order remains exactly the source rotation in the durable dispatch log.
        queue = self.store.queue
        window = max(1,len(queue.sources))*self.width
        while (self.size < min(remaining, sum(room)+max(2*window,self.read_ahead)) and queue
               and any(cap>self.by_slot[i] for i,cap in enumerate(room))):
            self.stage(min(window, remaining-self.size))
        # The final partial group for a source is valid at the end of the target.
        if not queue or self.size==remaining:
            for source in list(self.open):
                self.finish(source)
        chosen = []
        for slot, pipeline in enumerate(self.bundles):
            while pipeline:
                source, record, jobs = pipeline[0]
                dropped = (source,record) in queue.declined
                if not dropped and len(jobs)>room[slot]:
                    break
                pipeline.popleft()
                self.by_slot[slot] -= len(jobs)
                self.size -= len(jobs)
                self.counts[source] -= len(jobs)
                if not dropped:
                    chosen.append((slot,jobs))
                    room[slot] -= len(jobs)
        return chosen
