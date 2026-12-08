from auth import UserManager


def run():
    manager = UserManager()
    manager.register("bhumi", "secret123")
    print(manager.login("bhumi", "secret123"))


run()