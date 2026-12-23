<script setup lang="ts">
import { ref } from "vue";
import { useApp, call, notify } from "./store";
const props = defineProps<{ id: string }>(),
  emit = defineEmits(["updated"]),
  s = useApp(),
  value = ref(-1);
async function submit() {
  await call("/records/" + props.id + "/corrections", "POST", {
    product: value.value,
  });
  notify("已记录纠错，保留原预测");
  emit("updated", value.value);
}
</script>
<template>
  <form class="actions" @submit.prevent="submit">
    <label
      >实际商品<select v-model="value">
        <option :value="-1">选择纠错商品</option>
        <option v-for="p in s.products" :value="p.id" :key="p.id">
          {{ p.name }}
        </option>
      </select></label
    ><button :disabled="value === -1">提交纠错</button>
  </form>
</template>
