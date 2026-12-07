

ORIG = ('person', 'rider', 'pedestrian', 'bicyclist')

class PersonSet(tuple):
    def __new__(cls):
        return super().__new__(cls, ORIG)

    def __contains__(self, c):
        return tuple.__contains__(self, c) or (isinstance(c, str) and c.startswith("human.pedestrian"))
