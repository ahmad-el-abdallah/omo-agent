/* The Vulkan functions the backend calls (backend_vulkan.c, vk_chain.c), taken from the
 * loader at run time instead of linked: no binary built with VK=1 names libvulkan.so.1
 * or vulkan-1.dll among the libraries it needs, so it starts on a machine with no Vulkan
 * at all (the release archives are built with VK=1) and runs on the CPU there.
 * omega_vk_load (backend_vulkan.c) opens the loader the first time a device is asked for
 * and fills one pointer per function below; the macros at the end send every call in the
 * files that include this header through them. A function the backend starts calling
 * joins OMEGA_VK_FUNCS and gets its #define, or the build fails (no prototype, and no
 * library to link it from). */
#ifndef OMEGA_VK_LOAD_H
#define OMEGA_VK_LOAD_H
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#define OMEGA_VK_FUNCS(X) \
    X(vkAllocateCommandBuffers) X(vkAllocateDescriptorSets) X(vkAllocateMemory) \
    X(vkBeginCommandBuffer) X(vkBindBufferMemory) X(vkCmdBindDescriptorSets) \
    X(vkCmdBindPipeline) X(vkCmdCopyBuffer) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdFillBuffer) \
    X(vkCmdSetEvent) X(vkCmdWaitEvents) X(vkCreateEvent) X(vkDestroyEvent) X(vkResetEvent) X(vkSetEvent) X(vkGetEventStatus) \
    X(vkCmdPipelineBarrier) X(vkCmdPushConstants) X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) X(vkCreateBuffer) X(vkCreateCommandPool) \
    X(vkCreateComputePipelines) X(vkCreateDescriptorPool) X(vkCreateDescriptorSetLayout) \
    X(vkCreateDevice) X(vkCreateFence) X(vkCreateInstance) X(vkCreatePipelineCache) X(vkCreatePipelineLayout) \
    X(vkCreateQueryPool) X(vkCreateShaderModule) X(vkDestroyBuffer) X(vkDestroyCommandPool) \
    X(vkDestroyDescriptorPool) X(vkDestroyDescriptorSetLayout) X(vkDestroyDevice) \
    X(vkDestroyFence) X(vkDestroyInstance) X(vkDestroyPipeline) X(vkDestroyPipelineCache) X(vkDestroyPipelineLayout) \
    X(vkDestroyQueryPool) X(vkDestroyShaderModule) X(vkDeviceWaitIdle) X(vkEndCommandBuffer) \
    X(vkEnumerateDeviceExtensionProperties) X(vkEnumeratePhysicalDevices) \
    X(vkFreeCommandBuffers) X(vkFreeDescriptorSets) X(vkFreeMemory) \
    X(vkGetBufferDeviceAddress) X(vkGetBufferMemoryRequirements) X(vkGetDeviceProcAddr) \
    X(vkGetDeviceQueue) X(vkGetFenceStatus) X(vkGetInstanceProcAddr) \
    X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceMemoryProperties2) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPipelineCacheData) \
    X(vkGetQueryPoolResults) X(vkMapMemory) X(vkQueueSubmit) X(vkResetCommandBuffer) \
    X(vkResetDescriptorPool) X(vkResetFences) X(vkUnmapMemory) X(vkUpdateDescriptorSets) \
    X(vkWaitForFences)

#define OMEGA_VK_EXTERN(f) extern PFN_##f omega_##f;
OMEGA_VK_FUNCS(OMEGA_VK_EXTERN)
#undef OMEGA_VK_EXTERN

/* Open the loader (OMEGA_VK_LOADER, else the system's) and take every function above:
 * 1 when all are there; 0 with a line saying what is missing, every later call too. */
int omega_vk_load(void);

#define vkAllocateCommandBuffers omega_vkAllocateCommandBuffers
#define vkAllocateDescriptorSets omega_vkAllocateDescriptorSets
#define vkAllocateMemory omega_vkAllocateMemory
#define vkBeginCommandBuffer omega_vkBeginCommandBuffer
#define vkBindBufferMemory omega_vkBindBufferMemory
#define vkCmdBindDescriptorSets omega_vkCmdBindDescriptorSets
#define vkCmdBindPipeline omega_vkCmdBindPipeline
#define vkCmdCopyBuffer omega_vkCmdCopyBuffer
#define vkCmdDispatch omega_vkCmdDispatch
#define vkCmdDispatchIndirect omega_vkCmdDispatchIndirect
#define vkCmdFillBuffer omega_vkCmdFillBuffer
#define vkCmdPipelineBarrier omega_vkCmdPipelineBarrier
#define vkCmdPushConstants omega_vkCmdPushConstants
#define vkCmdResetQueryPool omega_vkCmdResetQueryPool
#define vkCmdWriteTimestamp omega_vkCmdWriteTimestamp
#define vkCreateBuffer omega_vkCreateBuffer
#define vkCreateCommandPool omega_vkCreateCommandPool
#define vkCreateComputePipelines omega_vkCreateComputePipelines
#define vkCreateDescriptorPool omega_vkCreateDescriptorPool
#define vkCreateDescriptorSetLayout omega_vkCreateDescriptorSetLayout
#define vkCreateDevice omega_vkCreateDevice
#define vkCreateFence omega_vkCreateFence
#define vkCmdSetEvent omega_vkCmdSetEvent
#define vkCmdWaitEvents omega_vkCmdWaitEvents
#define vkCreateEvent omega_vkCreateEvent
#define vkDestroyEvent omega_vkDestroyEvent
#define vkResetEvent omega_vkResetEvent
#define vkSetEvent omega_vkSetEvent
#define vkGetEventStatus omega_vkGetEventStatus
#define vkCreateInstance omega_vkCreateInstance
#define vkCreatePipelineCache omega_vkCreatePipelineCache
#define vkCreatePipelineLayout omega_vkCreatePipelineLayout
#define vkCreateQueryPool omega_vkCreateQueryPool
#define vkCreateShaderModule omega_vkCreateShaderModule
#define vkDestroyBuffer omega_vkDestroyBuffer
#define vkDestroyCommandPool omega_vkDestroyCommandPool
#define vkDestroyDescriptorPool omega_vkDestroyDescriptorPool
#define vkDestroyDescriptorSetLayout omega_vkDestroyDescriptorSetLayout
#define vkDestroyDevice omega_vkDestroyDevice
#define vkDestroyFence omega_vkDestroyFence
#define vkDestroyInstance omega_vkDestroyInstance
#define vkDestroyPipeline omega_vkDestroyPipeline
#define vkDestroyPipelineCache omega_vkDestroyPipelineCache
#define vkDestroyPipelineLayout omega_vkDestroyPipelineLayout
#define vkDestroyQueryPool omega_vkDestroyQueryPool
#define vkDestroyShaderModule omega_vkDestroyShaderModule
#define vkDeviceWaitIdle omega_vkDeviceWaitIdle
#define vkEndCommandBuffer omega_vkEndCommandBuffer
#define vkEnumerateDeviceExtensionProperties omega_vkEnumerateDeviceExtensionProperties
#define vkEnumeratePhysicalDevices omega_vkEnumeratePhysicalDevices
#define vkFreeCommandBuffers omega_vkFreeCommandBuffers
#define vkFreeDescriptorSets omega_vkFreeDescriptorSets
#define vkFreeMemory omega_vkFreeMemory
#define vkGetBufferDeviceAddress omega_vkGetBufferDeviceAddress
#define vkGetBufferMemoryRequirements omega_vkGetBufferMemoryRequirements
#define vkGetDeviceProcAddr omega_vkGetDeviceProcAddr
#define vkGetDeviceQueue omega_vkGetDeviceQueue
#define vkGetFenceStatus omega_vkGetFenceStatus
#define vkGetInstanceProcAddr omega_vkGetInstanceProcAddr
#define vkGetPhysicalDeviceFeatures2 omega_vkGetPhysicalDeviceFeatures2
#define vkGetPhysicalDeviceMemoryProperties omega_vkGetPhysicalDeviceMemoryProperties
#define vkGetPhysicalDeviceMemoryProperties2 omega_vkGetPhysicalDeviceMemoryProperties2
#define vkGetPhysicalDeviceProperties omega_vkGetPhysicalDeviceProperties
#define vkGetPhysicalDeviceProperties2 omega_vkGetPhysicalDeviceProperties2
#define vkGetPhysicalDeviceQueueFamilyProperties omega_vkGetPhysicalDeviceQueueFamilyProperties
#define vkGetPipelineCacheData omega_vkGetPipelineCacheData
#define vkGetQueryPoolResults omega_vkGetQueryPoolResults
#define vkMapMemory omega_vkMapMemory
#define vkQueueSubmit omega_vkQueueSubmit
#define vkResetCommandBuffer omega_vkResetCommandBuffer
#define vkResetDescriptorPool omega_vkResetDescriptorPool
#define vkResetFences omega_vkResetFences
#define vkUnmapMemory omega_vkUnmapMemory
#define vkUpdateDescriptorSets omega_vkUpdateDescriptorSets
#define vkWaitForFences omega_vkWaitForFences
#endif
