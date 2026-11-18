// Frame generation: what the layer (VkLayer_tf3_dlss.dll, below the Vulkan loader) and the frame
// generation host in version.dll (above it, with NVIDIA Streamline) say to each other.
//
// Streamline has to see the game's Vulkan calls before the loader does, so it can't live in the
// layer. version.dll routes those calls through it and, at every present of the game, asks the layer
// for this frame's inputs: the motion vectors (camera + vehicles + animated models), depth and the
// scene before the UI, all made by the layer while it upscaled the frame.
//
// The layer exports the functions below (C, no name mangling); version.dll finds them with
// GetProcAddress once the layer is loaded. Bump kTf3FgBridgeVersion with any change to Tf3FgInputs.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#define TF3_FG_BRIDGE_VERSION 1u

struct Tf3FgImage {
    VkImage image;
    VkImageView view;
    VkFormat format;
    VkImageLayout layout;  // the layout it is in when the frame's last command buffer has run
    VkImageUsageFlags usage;
    uint32_t width, height;
};

struct Tf3FgInputs {
    uint32_t version;      // TF3_FG_BRIDGE_VERSION
    uint32_t valid;        // 1: this frame was upscaled and has motion vectors; 0: no 3D frame (menu, loading)
    uint64_t frame;        // the layer's frame number
    Tf3FgImage depth;      // render size, R32_SFLOAT: GL-style depth (z_ndc + 1) / 2, not inverted
    Tf3FgImage mvec;       // render size, R16G16_SFLOAT: previous minus current position, in render pixels
    Tf3FgImage hudless;    // output size: the upscaled scene, before the UI
    float mvecScale[2];    // multiply the motion vectors by this to get them in [-1, 1] screen units
    float jitter[2];       // this frame's sub-pixel jitter in render pixels (depth was drawn with it)
    uint32_t reset;        // 1: the previous frame has no connection to this one
    uint32_t havePrevCamera;
    float camera[116];     // the game's camera block (shaders/pbr/view.h.glsl, 464 bytes) of this frame
    float prevCamera[116]; // and of the frame before (if havePrevCamera)
};

// version.dll calls this once, when frame generation is up. From then on the layer leaves its
// once-per-frame present work to tf3dlss_FgGamePresent: with frame generation on, Streamline
// presents twice per game frame through the layer.
typedef int(VKAPI_PTR* PFN_tf3dlss_FgAttach)(uint32_t version);
// This frame's inputs. Call at the game's present, before tf3dlss_FgGamePresent.
typedef int(VKAPI_PTR* PFN_tf3dlss_FgGetInputs)(Tf3FgInputs* out);
// The layer's once-per-frame present work (frame counter, hotkeys, cfg reload, statistics).
typedef void(VKAPI_PTR* PFN_tf3dlss_FgGamePresent)(VkQueue queue, const VkPresentInfoKHR* info);
// Optional (newer layers): call in vkDestroyDevice before shutting Streamline down; the layer releases its
// NGX feature, as Streamline's shutdown takes the process-wide NGX down with it.
typedef void(VKAPI_PTR* PFN_tf3dlss_FgBeforeShutdown)();
