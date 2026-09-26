"""Portable command-group helper used by the extracted operation interface."""

from .recipe_validation import recipe_parts


def commands(deck):
    groups = {}
    for scope, line in recipe_parts(deck)[1]:
        groups.setdefault(scope + "|" + line.split()[0], []).append(line)
    return groups
