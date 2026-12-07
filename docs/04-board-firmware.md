# 04 — STM32F469I-DISCO companion display firmware

Status: plan only. Build after the PC side works (design spec phase 6).

## Hardware facts

- MCU STM32F469NIH6, Cortex-M4F @ 180 MHz, 2 MB flash, 384 KB SRAM (incl. 64 KB CCM)
- 16 MB SDRAM (FMC), 16 MB QSPI NOR, microSD slot
- 4" 800×480 MIPI-DSI panel (2-lane), capacitive touch FT6x06
- **Rev B-02 → OTM8009A** panel driver. (Boards from B08/C01 use NT35510 — not this one.)
- Touch I2C address changed on some revision: **probe the bus**, don't hard-code.
- USB OTG FS on the micro-AB connector for the host link; ST-LINK VCP stays free for logs.

## Stack

| Layer | Choice |
|---|---|
| Project/build | CubeMX `.ioc` + CMake, STM32Cube extension in VS Code |
| Display | HAL LTDC + DSI + **STM32469I-Discovery BSP** (copy BSP + `Components/otm8009a`, `ft6x06` from STM32CubeF4; CubeMX doesn't generate BSP) |
| Orientation | **Portrait 480×800 at panel init** (BSP orientation option / OTM8009A MADCTL) so no per-frame rotation; LVGL software rotation only as fallback |
| Graphics | LVGL v9, DMA2D for fills/blits/blending, 2 frame buffers in SDRAM |
| Colour depth | RGB888 frame buffers preferred (3D-render gradients band in RGB565); else RGB565 with dithered assets |
| RTOS | FreeRTOS (CMSIS-RTOS2): USB rx + protocol task, avatar state machine task, LVGL tick/render task |
| USB | CubeMX USB_DEVICE middleware, CDC class |
| Assets | Avatar pack on microSD (FatFS) → loaded into SDRAM at boot; small fallback pack in QSPI |

**Clock tree check (phase 1):** 180 MHz core, 48 MHz USB and the LTDC pixel clock must all
resolve; ST's examples feed USB 48 MHz and LTDC from PLLSAI.

## Memory budget

- Frame buffers: 480×800×3 B = 1.15 MB each → 2.3 MB double-buffered (RGB888)
- Base image (piping off): 1.15 MB
- Face rectangles: framing B is a native 1:1 crop, so each is ~240×200 px → ~145 KB RGB888 (~95 KB RGB565)
- Glow layer: A8, ~384 KB full-frame or much less as cropped strips; tinted by DMA2D (A8 + fixed colour)
- Plenty of headroom in 16 MB SDRAM.

Note: DMA2D blends (alpha), it doesn't add. The PC recolour test used additive glow;
verify A8-tinted alpha blending looks close enough, or pre-bake glow per colour.

## Host link protocol

- COBS-framed packets with CRC16 over USB CDC.
- Messages mirror the event bus: `STATE`, `EMOTION`, `MOUTH(level)`, `CAPTION(text)`,
  `MUTE`, `PING/STATUS`. Board → host: `STATUS`, `TOUCH` (later).

## Phases

1. Panel bring-up in portrait, test pattern, touch aligned (probe address).
2. USB CDC link + framed protocol; Python CLI drives states.
3. Sprite avatar: base + face rectangles + tinted glow; state machine; captions.
4. SD avatar pack loader + manifest.
5. Bridge from the PC event bus; mouth level sync during speech.
6. Polish: brightness, sleep on idle, reconnect.
