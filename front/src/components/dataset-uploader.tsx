"use client"

import type React from "react"

import { useState } from "react"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { UploadCloud, Database, FileSpreadsheet } from "lucide-react"

export function DatasetUploader() {
  const [uploadMethod, setUploadMethod] = useState("file")
  const [file, setFile] = useState<File | null>(null)
  const [dataPreview, setDataPreview] = useState<string[][] | null>(null)
  const [datasetName, setDatasetName] = useState("")
  const [isUploaded, setIsUploaded] = useState(false)

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0]
      setFile(selectedFile)
      setDatasetName(selectedFile.name.replace(/\.[^/.]+$/, ""))

      // Preview CSV file
      if (selectedFile.type === "text/csv") {
        const reader = new FileReader()
        reader.onload = (event) => {
          if (event.target?.result) {
            const content = event.target.result as string
            const lines = content.split("\n").slice(0, 6) // Get header + 5 rows
            const parsedData = lines.map((line) => line.split(",").map((item) => item.trim()))
            setDataPreview(parsedData)
          }
        }
        reader.readAsText(selectedFile)
      }
    }
  }

  const handleUpload = () => {
    // In a real app, this would send the file to the backend
    setIsUploaded(true)
  }

  const sampleDatasets = [
    { name: "Iris", features: 4, samples: 150, description: "Classification of iris plants" },
    { name: "Boston Housing", features: 13, samples: 506, description: "Housing prices in Boston" },
    { name: "Wine Quality", features: 11, samples: 4898, description: "Red wine quality ratings" },
    { name: "Diabetes", features: 8, samples: 442, description: "Diabetes progression" },
  ]

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle>Dataset Management</CardTitle>
        <CardDescription>Upload or select a dataset for training your model</CardDescription>
      </CardHeader>
      <CardContent>
        <Tabs value={uploadMethod} onValueChange={setUploadMethod}>
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="file">File Upload</TabsTrigger>
            <TabsTrigger value="sample">Sample Datasets</TabsTrigger>
            <TabsTrigger value="paste">Paste Data</TabsTrigger>
          </TabsList>

          <TabsContent value="file" className="space-y-4 pt-4">
            <div className="grid w-full items-center gap-4">
              <div className="flex flex-col space-y-1.5">
                <Label htmlFor="dataset-name">Dataset Name</Label>
                <Input
                  id="dataset-name"
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value)}
                  placeholder="Enter a name for your dataset"
                />
              </div>

              <div className="flex flex-col space-y-1.5">
                <Label htmlFor="dataset-file">Upload CSV File</Label>
                <div className="flex items-center gap-2">
                  <Input id="dataset-file" type="file" accept=".csv" onChange={handleFileChange} />
                  <Button onClick={handleUpload} disabled={!file || isUploaded}>
                    <UploadCloud className="mr-2 h-4 w-4" />
                    {isUploaded ? "Uploaded" : "Upload"}
                  </Button>
                </div>
              </div>
            </div>

            {dataPreview && (
              <div className="mt-6">
                <h3 className="text-sm font-medium mb-2">Data Preview</h3>
                <div className="rounded-md border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        {dataPreview[0]?.map((header, i) => (
                          <TableHead key={i}>{header}</TableHead>
                        ))}
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {dataPreview.slice(1).map((row, i) => (
                        <TableRow key={i}>
                          {row.map((cell, j) => (
                            <TableCell key={j}>{cell}</TableCell>
                          ))}
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
                <div className="mt-2 text-sm text-muted-foreground">
                  Showing {dataPreview.length - 1} of {file?.size ? Math.round(file.size / 100) : "?"} rows
                </div>
              </div>
            )}
          </TabsContent>

          <TabsContent value="sample" className="pt-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {sampleDatasets.map((dataset) => (
                <Button
                  key={dataset.name}
                  variant="outline"
                  className="h-auto p-4 justify-start text-left flex flex-col items-start"
                  onClick={() => {
                    setDatasetName(dataset.name)
                    setIsUploaded(true)
                  }}
                >
                  <div className="flex items-center w-full">
                    <FileSpreadsheet className="h-8 w-8 mr-2" />
                    <div className="flex-1">
                      <div className="font-medium">{dataset.name}</div>
                      <div className="text-xs text-muted-foreground mt-1">{dataset.description}</div>
                    </div>
                  </div>
                  <div className="flex justify-between w-full mt-2 text-xs text-muted-foreground">
                    <span>{dataset.features} features</span>
                    <span>{dataset.samples} samples</span>
                  </div>
                </Button>
              ))}
            </div>
          </TabsContent>

          <TabsContent value="paste" className="space-y-4 pt-4">
            <div className="grid w-full gap-1.5">
              <Label htmlFor="data-name">Dataset Name</Label>
              <Input
                id="data-name"
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                placeholder="Enter a name for your dataset"
              />
            </div>
            <div className="grid w-full gap-1.5">
              <Label htmlFor="data-paste">Paste CSV Data</Label>
              <textarea
                id="data-paste"
                className="flex min-h-[200px] w-full rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
                placeholder="Paste your CSV data here..."
              />
              <Button className="mt-2" onClick={() => setIsUploaded(true)}>
                <Database className="mr-2 h-4 w-4" />
                Parse Data
              </Button>
            </div>
          </TabsContent>
        </Tabs>
      </CardContent>
      <CardFooter className="flex justify-between border-t p-4">
        <div className="text-sm text-muted-foreground">
          {isUploaded ? `Dataset "${datasetName}" is ready for use` : "No dataset uploaded yet"}
        </div>
        <Button disabled={!isUploaded} variant="outline">
          Manage Datasets
        </Button>
      </CardFooter>
    </Card>
  )
}
