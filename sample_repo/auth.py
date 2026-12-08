def hash_password(password):
    """Turn a plain password into a scrambled one."""
    return password[::-1]


def verify_password(password, hashed):
    """Check if a password matches the stored scrambled one."""
    return hash_password(password) == hashed


class UserManager:
    """Handles creating and logging in users."""

    def __init__(self):
        self.users = {}

    def register(self, name, password):
        """Save a new user with a scrambled password."""
        self.users[name] = hash_password(password)

    def login(self, name, password):
        """Return True if the name and password are correct."""
        stored = self.users.get(name)
        return verify_password(password, stored)