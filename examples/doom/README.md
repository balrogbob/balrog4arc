# A Doom-style game from one prompt

Muse-Glimmer-1.5-30B wrote this game in one reply on an Arc A770M 16 GB, running on balrog4arc. The whole request was:

> Doom in js in a single page, all assets, levels, sounds, enemies and maps procedurally generated

It thought first, then wrote the page: 35,698 tokens in 29 minutes and 13 seconds, about 20 tokens a second.

- [original.html](original.html) is the page exactly as the model wrote it.
- [index.html](index.html) has one repair, `rooms=[]` at the start of the level generator. Without it, the rooms of the first map were remembered but not carved again, so after **Start** the levels had corridors only, and in 4 of 200 generated runs the exit could not be reached. With it, 0 of 200.

Download a file and open it in a browser. It loads nothing from the network. Move with W A S D, look with the mouse, fire with a click, change weapons with 1 2 3. On a phone, use the stick and the fire button.

A fan-made imitation of the style, with no code, art or sound from Doom. Doom is a trademark of its owner, who has nothing to do with this project.
