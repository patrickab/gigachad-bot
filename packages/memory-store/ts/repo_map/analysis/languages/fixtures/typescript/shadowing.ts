import { one } from "./b";

one();

export function parameterShadows(one: number): number {
  return one + 1;
}

export function localShadows(): void {
  const one = 2;
  console.log(one);
}

export const arrow = (one: string) => one;

for (const one of [1, 2]) {
  console.log(one);
}

try {
  one();
} catch (one) {
  console.log(one);
}

{
  const { one } = { one: 3 };
  console.log(one);
}
