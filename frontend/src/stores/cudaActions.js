/** Host CUDA toolkit actions (canonical `/api/cuda` surface). */

import { ref } from 'vue'
import axios from 'axios'

export function useCudaActions() {
  const cudaStatus = ref({})

  async function fetchCudaStatus() {
    const { data } = await axios.get('/api/cuda/status')
    cudaStatus.value = data
    return data
  }

  async function installCuda(params) {
    const { data } = await axios.post('/api/cuda/install', params)
    return data
  }

  async function activateCuda(params) {
    const { data } = await axios.post('/api/cuda/activate', params)
    await fetchCudaStatus()
    return data
  }

  async function uninstallCuda(params = {}) {
    const { data } = await axios.post('/api/cuda/uninstall', params)
    await fetchCudaStatus()
    return data
  }

  async function cleanupCudaInstallers() {
    const { data } = await axios.post('/api/cuda/cleanup')
    await fetchCudaStatus()
    return data
  }

  return {
    cudaStatus,
    fetchCudaStatus,
    installCuda,
    activateCuda,
    uninstallCuda,
    cleanupCudaInstallers,
  }
}
