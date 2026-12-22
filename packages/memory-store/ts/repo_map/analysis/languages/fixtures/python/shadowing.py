from pkg.x import run, item

run()


def wrapper(run):
    return run()


def loop():
    for item in range(3):
        item.go()


squares = [run for run in range(3)]
item.call(run=1)
