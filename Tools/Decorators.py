from functools import wraps
from time import time


def timing(f):
    @wraps(f)
    def wrap(*args, **kw):
        ts = time()
        result = f(*args, **kw)
        te = time()
        print('func:%r args:[%r, %r] took: %2.4f sec' % \
              (f.__name__, args, kw, te - ts))
        return result

    return wrap


def aquaint(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Check if any arguments are numpy arrays
        result = func(*args, **kwargs)
        object_type = type(result)
        print("Object type of: ", object_type)
        match type(result):
            case np.dtype:
                print("Array (max, min): (", np.min(result), ", ", np.max(result), ")")
                print("Array shape: ", result.shape)
            case np.ndarray:
                print("Array (max, min): (", np.min(result), ", ", np.max(result), ")")
                print("Array shape: ", result.shape)
            case default:
                if isinstance(result, set):
                    if result:
                        print("Set length: ", len(result))
                    else:
                        print("Set is empty")
                if isinstance(result, tuple):
                    if result:
                        print("Tuple length: ", len(result))
                    else:
                        print("Tuple is empty")
                if isinstance(result, list):
                    if result:
                        print("List length: ", len(result))
                        print("(First, last): (", result[0], ", ", result[len(result) - 1])
                    else:
                        print("List is empty")
        return result
    return wrapper


import os
import psutil

# inner psutil function
def process_memory():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return mem_info.rss

# decorator function
def profile(func):
    def wrapper(*args, **kwargs):

        mem_before = process_memory()
        result = func(*args, **kwargs)
        mem_after = process_memory()
        print("{}:consumed memory: {:,}".format(
            func.__name__,
            mem_before, mem_after, mem_after - mem_before))

        return result
    return wrapper