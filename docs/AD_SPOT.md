# Ad spots from a brief

The **MiniMax H3 Ad Spot** workflow turns a few lines about a product into a vertical 8 second
advert with sound. It draws the brand's logo, product and actor, or takes loaded pictures of them,
composes an opening frame with both in it, plans the shot second by second, films it, and finishes
it with captions, brand text over the closing shot and a logo bumper.

Graph: [`minimax-h3-ad-spot.json`](workflows/minimax-h3-ad-spot.json). Every input, output and
tooltip of its nodes is in [`NODES.md`](../NODES.md).

<img src="images/ad-spot/kettle-and-crow.jpg" alt="Kettle and Crow: a crow on a kettle logo, a kraft paper cup printed with it, an actor in a mustard coat, then four frames of the advert: the opening frame under a rainy awning, a sip, the cup raised above a brand panel, and a white logo bumper" width="1000">

## Mock adverts made with it

Each strip is one run. On the left is the brand kit drawn from three short descriptions. On the
right are four frames of the advert filmed from it.

<img src="images/ad-spot/tarn.jpg" alt="Tarn insulated bottles: logo, steel bottle and actor, then a man on a mountain ridge at dawn who drinks and lifts the bottle to the camera" width="1000">

<img src="images/ad-spot/solene.jpg" alt="Solene eyewear: logo, tortoiseshell sunglasses and actor, then a man in a sunlit street who looks up and holds the sunglasses to the camera" width="1000">

<img src="images/ad-spot/halden.jpg" alt="Halden daily repair cream: logo, frosted pump bottle and actor, then a woman in a bathroom who smooths the cream on her cheek and lifts the bottle" width="1000">

<img src="images/ad-spot/sunny-peel.jpg" alt="sunny peel sparkling lemon soda: logo, yellow can and actor, then a woman on a beach at golden hour who opens the can and drinks" width="1000">

## In five steps

1. Open the workflow. Everything to fill in is in the group named **Inputs**.
2. In **Brief**, say what the product is, who is in the shot, where they are, and what they do with
   the product.
3. Type the **Spoken line**, the **Voice** that says it, the **Tagline**, the **Call to action**
   and the **Brand colour**.
4. Load a **Logo**, a **Product** picture and an **Actor** picture. With no pictures to hand, turn
   on **Make the brand kit from text** and describe the three instead.
5. Run it. The finished advert appears in the last **Save Video** node and is written to
   `ComfyUI/output/video`.

## What happens during a run

The six boxes in the **Ad Spot** group run left to right.

| Stage | What it does | Where to see it |
|---|---|---|
| **Ad Spot Models** | Loads the models once for every other stage | |
| **Ad Spot Brand Kit** | Draws the logo, the product with that logo printed on it, and the actor, or passes on the loaded pictures | Three **Preview Image** nodes |
| **Ad Spot First Frame** | Composes the opening picture: that actor with that product in the place the brief names | **Preview Image**, and its caption in a **Display Any** |
| **Ad Spot Prompt** | Writes a treatment, plans the shot as timed beats, and assembles the MiniMax H3 prompt | Treatment and prompt in two **Display Any** nodes |
| **Ad Spot Video** | Films the shot from the opening picture, with voice, sound and music, in two passes | The first pass in a **Save Video**, as a proof |
| **Ad Spot Finish** | Burns in captions, lays brand text over the closing shot and adds the logo bumper | The final **Save Video**, and the card in a **Preview Image** |

## Inputs

| Input | Holds | Example |
|---|---|---|
| **Brief** | The product, the person, the place and the action, then the message and the tone | `Product: Tarn, an insulated steel water bottle with an orange cap. A man in his forties in a red fleece stands on a mountain ridge at dawn, holding the bottle by its body in one hand. He unscrews the orange cap with his other hand, takes a long drink and looks out over the valley.` |
| **Spoken line** | The words spoken, exactly | `Worth the climb.` |
| **Voice** | Who says it and how. A voice described as a narrator is heard off screen and nobody on screen speaks | `his own low, slightly out-of-breath voice`, `a calm, low female narrator` |
| **Tagline** | The bold line on the brand panel and the bumper | `Cold at the summit.` |
| **Call to action** | The smaller line under it | `Tarn insulated bottles.` |
| **Brand colour** | Colour of the panel and bumper text, as `#RRGGBB` | `#1E4D3A` |
| **Logo**, **Product**, **Actor** | Pictures of each, on a plain background | |
| **Logo description**, **Product description**, **Actor description** | What to draw when the kit is made from text | `A logo for "Tarn", an outdoor drinkware brand: the wordmark "TARN" in bold condensed sans-serif capitals, dark forest green, with a simple flat icon of a mountain peak above a lake line above it.` |
| **First frame**, **Last frame (optional)** | A ready opening picture, and a closing picture to land on | |
| **Spot length (seconds)** | Length of the filmed shot. 8 is one continuous take | `8` |

## Switches

| Switch | On | Off |
|---|---|---|
| **Make the brand kit from text** | The logo, product and actor are drawn from their descriptions | The loaded pictures are used |
| **First frame from the brief (H3 Image)** | The opening picture is drawn | The loaded **First frame** is used |
| **First frame uses the product and actor** | The opening picture shows that product and that actor | It is drawn from the brief alone |
| **Use last frame** | The shot ends on the loaded **Last frame** | The ending is free |
| **Burn in captions** | The spoken line is captioned on the frames it is spoken on | No captions |
| **Brand text over the closing shot** | A panel with the logo, tagline and call to action fades in over the last 2 seconds, and the action and the line finish before it | No panel |
| **Bumper with the logo** | A full-frame card with the logo, tagline and call to action is added | No bumper |
| **Bumper at the start** | The bumper opens the advert | The bumper closes it |
| **Bumper dissolve** | Half a second of dissolve between bumper and footage | A hard cut |
| **Draft size (1 MP)** | The shot is filmed at 1 megapixel | 2 megapixels |
| **Sound from stage 1** | The sound of the first pass is kept | The refined sound is used |

**Recipe** picks how the shot is filmed: `0` is the two-pass quality recipe every mock above was
made with.

## What comes out

| Output | Is |
|---|---|
| Final **Save Video** | The advert: `ComfyUI/output/video/ad_spot_quality_1mp_00001_.mp4` |
| Proof **Save Video** | The first filming pass, before refinement and without captions or brand text |
| Kit previews | The logo, product and actor in use |
| First frame preview and caption | The opening picture and the description it was drawn from |
| Treatment and prompt | What the plan says happens in each second |
| Brand card preview | The panel or bumper as it appears in the advert |

## A brief that films well

| Write | So that |
|---|---|
| Where the product is when the shot starts: `holding the bottle by its body in one hand` | The opening picture and the plan agree on the first second |
| Every step a hand takes: `unscrews the cap with his other hand, takes a long drink` | A closed bottle is opened before anyone drinks from it |
| What each hand does with a pump, tube or jar: `presses the pump once onto the fingertips of her other hand` | The product stays in one hand and the other applies it |
| A worn product as already worn: `wearing the sunglasses, his hands empty at his sides` | One pair appears, not one worn and one held |
| One action that takes about four seconds | It plays at real speed in a 6 second window |
| A spoken line of two to five words | It fits beside the action, at about 0.4 seconds a word |
| `A narrator says the line.` or `She says the line herself, to the camera.` | The voice is off screen or lip-synced as intended |
| The same wording for the logo in the product description: `printed on its front with the "Tarn" logo from the attached picture` | The product carries the logo as drawn |

## What it needs

| Needs | Detail |
|---|---|
| Models | MiniMax H3 video and MiniMax H3 Image with their text encoder and VAEs, Qwen3.5 9B as the writer, the DMAD 4-step and Acc 8-step LoRAs, the Steppe H3 to FLUX.2 translator and `flux2-vae_small`. Opening the workflow offers each missing file for download; all are listed in [`MODELS.md`](MODELS.md) |
| Custom nodes | WAS Node Suite |
| Memory | 24 GB of VRAM |
| Time | About 16 minutes for a full run with the kit drawn from text on an RTX 4090, about 13 with loaded pictures |

## Troubleshooting

| Seen | Do |
|---|---|
| The product is put down and another one picked up | Say in the brief where the product is at the start, and leave out any step the opening picture already shows done |
| The opening picture shows two of the product | Describe the product as already in place: worn, held, or standing where it starts |
| The logo on the product differs from the logo | Refer to the logo as `the logo from the attached picture` in the product description and leave its typeface out of that description |
| Stray lettering around the logo | Keep the logo description to the wordmark, one icon and the colours, ending `nothing else on the page` |
| The line is spoken by the wrong person | Put `narrator` in **Voice** for a voice-over; describe the voice as `his own` or `her own` for a line to camera |
| The closing panel covers the product | Leave **Brand text over the closing shot** on: the plan then lifts the product above the panel. With a loaded last frame, compose that frame with the lower fifth clear |
| The advert has no brand text | Check **Tagline** and **Call to action** are filled and the two brand switches are on |
| A run ends with no video and no error | The plan did not come back as JSON, which stops the run quietly. Run it again; a brief with one person and one action plans most reliably |
