# VST3 and CLAP plugins in ComfyUI

**Synth Plugin** plays notes on an instrument plugin, **Audio Plugin** puts a clip through an effect, and **Plugin Knob Motion**
moves a knob in time with the music. The plugin's knobs and sounds are laid out on the node. Nothing is installed for it: the host is
part of the pack, written in Python.

## Turning it on

Plugins are **off** until this line is in `config.yaml`, in the `features:` group. ComfyUI is restarted after the change.

```yaml
features:
  plugins: true
```

`config.yaml` lies in `ComfyUI/user/was-node-suite/`.

> A plugin is a program, and it runs with the same rights as ComfyUI. The nodes start only plugins already installed on the
> machine. [`SECURITY.md`](../SECURITY.md#audio-plugins) states what a plugin is given and what a workflow can ask for.

## Inside ComfyUI, or apart

| `plugins.separate_process` | |
|---|---|
| `false`, as it comes | Plugins run inside ComfyUI, as they do in a music program. No process is started. A plugin that crashes can close ComfyUI |
| `true` | Each plugin in use runs in a process of its own. One that crashes or hangs is ended alone, and the node says so |

```yaml
plugins:
  separate_process: true
```

ComfyUI is restarted after the change. The sound is the same either way.

## Where plugins are looked for

| System | Folders |
|---|---|
| Windows | `C:\Program Files\Common Files\VST3`<br>`C:\Program Files\Common Files\CLAP`<br>`%LOCALAPPDATA%\Programs\Common\VST3`<br>`%LOCALAPPDATA%\Programs\Common\CLAP` |
| macOS | `/Library/Audio/Plug-Ins/VST3` and `/CLAP`<br>`~/Library/Audio/Plug-Ins/VST3` and `/CLAP` |
| Linux | `/usr/lib/vst3`, `/usr/local/lib/vst3`, `~/.vst3`<br>`/usr/lib/clap`, `/usr/local/lib/clap`, `~/.clap` |

More folders go under `plugins.folders`:

```yaml
plugins:
  folders: ['D:/Audio/VST3']
```

| Format | |
|---|---|
| VST3 | Played |
| CLAP | Played |
| VST2 (`.dll`) | Not played. Most makers offer the same plugin as VST3 |
| Audio Units, AAX | Not played |
| 32-bit plugins | Not played |

## The nodes

| Node | Takes | Gives |
|---|---|---|
| **Synth Plugin** | `notes` from **Synth Notes**, **MIDI Load**, **Synth Drum Pattern** or **Synth Notes from Beats** | The instrument's sound. The notes' tempo drives its own rhythms |
| **Audio Plugin** | An `AUDIO` clip | The clip through the effect, before and after on the node |
| **Plugin Knob Motion** | A knob's name and a pattern | `motions` for either node: a wobble whose speed changes from beat to beat, steps, a ramp, or a rise and fall on every note |

**Show the plugin's knobs** on the node opens the plugin and lays its knobs out on pages of dials, menus and switches. The plugin's
own window is never opened.

![Surge XT's oscillators on the panel, in a window of its own](images/plugin-panel.jpg)

| On the panel | |
|---|---|
| Pages | The plugin's own groups, such as Oscillators and Filters. **A** and **B** are the two halves of a plugin that has them |
| Dial | Drag up or down. **Shift** is ten times finer. The arrow keys turn it too |
| Back to the preset | Double-click a dial, or press **Delete** on any knob |
| Type a value | Click the value, write it as the plugin does, such as `440 Hz` or `-6 dB`, and press **Enter** |
| Right-click | The same two, and the knob's name copied for **Plugin Knob Motion** |
| Knobs in the accent colour | Turned on this node, and kept in the workflow. The mark on a dial is where the preset has it. **Turned** lists them all, and **Reset** puts them back |
| The preset's name | Lists the plugin's own sounds by folder. The arrows beside it step through them |
| Search | Finds a knob on any page, or a preset while they are listed |
| ⤢ | The panel in a window of its own |
| `Show 12 that do nothing as it is set now` | Knobs the plugin has no use for with the choices made, such as those of an effect that is off |

Names, ranges and menus follow the choices made: an effect set to a reverb shows a reverb's knobs.

A menu shows a plugin on both nodes until it has been opened once. After that, instruments are on **Synth Plugin** and effects on
**Audio Plugin**.

## Presets

| Where a preset lies | How it is named |
|---|---|
| The system's VST3 preset folder for that maker and plugin | In the **Presets** list |
| Beside a plugin that lies in a folder of its own | In the **Presets** list |
| ComfyUI's `input` folder, or a folder under `paths.allow_read` | Its file name, typed or wired into `preset` |

`.vstpreset` files and `.fxp` files holding a plugin's own data are read. A plugin's private preset format is not.

## Speeds for a wobble

`pattern` on **Plugin Knob Motion** names one speed for each step.

| Written | Turns once every |
|---|---|
| `1/4` | beat |
| `1/8` | half beat |
| `1/8t` | third of a beat |
| `1/8d` | three quarters of a beat |
| `1/16` | quarter beat |
| `.` | rests at `low` |
| `-` | carries on as before |

## An example

[Trap into a half-time drop](WORKFLOWS.md#music-and-sound) plays an 808, a wobble bass and a talking bass on Surge XT, with
**Plugin Knob Motion** opening the filters in time. It needs [Surge XT](https://surge-synthesizer.github.io) as VST3 and plugins
turned on.

## Tested with

| Plugin | Formats | System |
|---|---|---|
| Surge XT 1.3.4 | VST3, CLAP | Windows 11 |
| Surge XT Effects 1.3.4 | VST3, CLAP | Windows 11 |
| Surge XT 1.3.4, Surge XT Effects 1.3.4 | VST3, CLAP | Ubuntu 24.04, under WSL |

macOS is supported in the code and has not been tested.

## Troubleshooting

| What is seen | What to do |
|---|---|
| The three nodes are missing | Set `features.plugins: true` and restart ComfyUI |
| `no audio plugins found` | Install the plugin as VST3 or CLAP in a folder above, or add its folder to `plugins.folders`, and restart ComfyUI |
| `gave no answer for 60 seconds` | The plugin waits for a licence or a window. Open it once in a music program and finish its set-up there |
| `crashed`, or ComfyUI closes | Try the plugin's other format, or another version of it. `plugins.separate_process: true` keeps ComfyUI running |
| `was given up on` | The plugin hung inside ComfyUI. Restart ComfyUI before using it again |
| `is an instrument` / `changes sound and plays no notes` | Use the other node |
| `several knobs hold` a name | Write more of the knob's name in **Plugin Knob Motion** |
| Two runs of one patch differ slightly | The plugin starts its waves at random places, as it does in a music program |
| The plugin's own window | It is not opened. Every knob the plugin lists is on the node |
| `is playing. Its knobs can be read once it has finished` | The panel asks again when the run ends, or when the message is pressed |
