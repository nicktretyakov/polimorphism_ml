"use client"

import { useState } from "react"
import { Card, CardContent } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Input } from "@/components/ui/input"
import { Slider } from "@/components/ui/slider"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"

export function NeuralNetworkConfig() {
  const [inputSize, setInputSize] = useState(10)
  const [hiddenSize, setHiddenSize] = useState(20)
  const [outputSize, setOutputSize] = useState(1)
  const [learningRate, setLearningRate] = useState(0.01)
  const [optimizer, setOptimizer] = useState("adam")
  const [epochs, setEpochs] = useState(100)

  return (
    <Card className="border-none shadow-none">
      <CardContent className="space-y-6 pt-6">
        <div className="grid grid-cols-3 gap-4">
          <div className="space-y-2">
            <Label htmlFor="input-size">Input Size</Label>
            <Input
              id="input-size"
              type="number"
              min={1}
              value={inputSize}
              onChange={(e) => setInputSize(Number(e.target.value))}
            />
            <p className="text-xs text-muted-foreground">Number of input features</p>
          </div>

          <div className="space-y-2">
            <Label htmlFor="hidden-size">Hidden Size</Label>
            <Input
              id="hidden-size"
              type="number"
              min={1}
              value={hiddenSize}
              onChange={(e) => setHiddenSize(Number(e.target.value))}
            />
            <p className="text-xs text-muted-foreground">Neurons in hidden layer</p>
          </div>

          <div className="space-y-2">
            <Label htmlFor="output-size">Output Size</Label>
            <Input
              id="output-size"
              type="number"
              min={1}
              value={outputSize}
              onChange={(e) => setOutputSize(Number(e.target.value))}
            />
            <p className="text-xs text-muted-foreground">Number of outputs</p>
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="learning-rate">Learning Rate: {learningRate}</Label>
          </div>
          <Slider
            id="learning-rate"
            min={0.0001}
            max={0.1}
            step={0.0001}
            value={[learningRate]}
            onValueChange={(value) => setLearningRate(value[0])}
          />
          <p className="text-xs text-muted-foreground">
            Step size for gradient descent. Lower values are more stable but train slower.
          </p>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="epochs">Epochs: {epochs}</Label>
          </div>
          <Slider
            id="epochs"
            min={10}
            max={500}
            step={10}
            value={[epochs]}
            onValueChange={(value) => setEpochs(value[0])}
          />
          <p className="text-xs text-muted-foreground">Number of complete passes through the training dataset.</p>
        </div>

        <div className="space-y-2">
          <Label htmlFor="optimizer">Optimizer</Label>
          <Select value={optimizer} onValueChange={setOptimizer}>
            <SelectTrigger id="optimizer">
              <SelectValue placeholder="Select optimizer" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="gradient-descent">Gradient Descent</SelectItem>
              <SelectItem value="adam">Adam</SelectItem>
              <SelectItem value="rmsprop">RMSprop</SelectItem>
              <SelectItem value="adagrad">AdaGrad</SelectItem>
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground">Algorithm used to update network weights during training.</p>
        </div>

        <div className="rounded-md bg-muted p-4">
          <h4 className="mb-2 text-sm font-medium">About Neural Networks</h4>
          <p className="text-sm text-muted-foreground">
            Neural networks are a series of algorithms that mimic the operations of a human brain to recognize
            relationships between vast amounts of data. They are particularly good at handling complex, non-linear
            relationships in data.
          </p>
        </div>
      </CardContent>
    </Card>
  )
}
