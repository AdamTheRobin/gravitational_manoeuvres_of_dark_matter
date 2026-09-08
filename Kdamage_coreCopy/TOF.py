import heapq
import numpy as np

def simulate_tof(tof, N, T):
    """
    tof ... doby letů částic
    N   ... max počet současně spuštěných částic
    T   ... kolik částic má doletět
    """
    heap = [(tof[i], i) for i in range(min(N, len(tof)))]
    heapq.heapify(heap)

    finished = 0
    idx = N
    last_finish = 0
    finished_indices = []

    while finished < T and heap:
        current_time, particle_idx = heapq.heappop(heap)
        finished += 1
        last_finish = current_time
        finished_indices.append(particle_idx)

        if finished == T:
            break

        if idx < len(tof):
            heapq.heappush(heap, (current_time + tof[idx], idx))
            idx += 1

    # 1) Doletěly:
    done = finished_indices

    # 2) Vypuštěné, ale ještě nedoletěly:
    still_flying = [idx for (endtime, idx) in heap]

    # 3) Ještě nebyly spuštěny:
    never_started = list(range(idx, len(tof)))

    return last_finish, done, still_flying, never_started

if __name__ == '__main__':
    N = 2
    T = 1000000
    tof = 1+np.abs(np.random.rand(N+T)*100)
    time, done, flying, never = simulate_tof(tof, N, T)

    print(np.mean(tof)*T/N)
    print("Čas T-té částice:", time)